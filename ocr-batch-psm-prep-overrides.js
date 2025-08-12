// ocr-batch-psm-prep-overrides.js
// ESM: ensure "type":"module" in package.json
import fs from "fs";
import path from "path";
import sharp from "sharp";
import { createWorker } from "tesseract.js";

/** ----- config ----- */
const WIDTH = 2600;
const DPI = "600";
const PAGE_PSMS = [3, 4, 6, 11];   // avoid OSD-triggering modes
const THRESHOLD_RETRY = 70;        // if below, re-sweep PSMs for this file
const MIN_GAIN = 2;                // require at least this gain to accept new PSM/prep
const WHITELIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz€.$,:-/_()@ ";

const TMP_DIR       = path.join(process.cwd(), "tmp");
const PSM_MAP_PATH  = path.join(process.cwd(), "psm-map.json");         // template -> psm
const PSM_OVR_PATH  = path.join(process.cwd(), "psm-overrides.json");   // filename -> psm
const PREP_OVR_PATH = path.join(process.cwd(), "prep-overrides.json");  // filename -> "soft"|"bw"

/** ----- helpers ----- */
const isImage = (p) => /\.(png|jpe?g|bmp|tiff?|webp)$/i.test(p);
const prefixOf = (filename) => {
  const i = filename.indexOf("_");
  return i > 0 ? filename.slice(0, i) : "default";
};

// silence engine chatter (stderr + console) while fn runs
async function withSilence(fn) {
  const oldErr = process.stderr.write;
  const oldLog = console.log, oldWarn = console.warn, oldError = console.error;
  process.stderr.write = () => true;
  console.log = () => {};
  console.warn = () => {};
  console.error = () => {};
  try { return await fn(); }
  finally { process.stderr.write = oldErr; console.log = oldLog; console.warn = oldWarn; console.error = oldError; }
}

// profile A: soft grayscale (good for small/compressed)
async function prepSoft(inputPath, outPath) {
  await sharp(inputPath)
    .resize({ width: WIDTH, withoutEnlargement: true, kernel: sharp.kernel.lanczos3 })
    .grayscale()
    .normalize()
    .gamma(1.15)
    .sharpen({ sigma: 0.8 })
    .trim()
    .rotate()
    .toFile(outPath);
}

// profile B: light binarization (helps some clean scans)
async function prepBW(inputPath, outPath) {
  await sharp(inputPath)
    .resize({ width: WIDTH, withoutEnlargement: true, kernel: sharp.kernel.lanczos3 })
    .grayscale()
    .normalize()
    .linear(1.2, -30)
    .median(1)
    .threshold(160)
    .trim()
    .rotate()
    .toFile(outPath);
}

async function pageConfidence(worker, imgPath, psm) {
  const { data } = await withSilence(() =>
    worker.recognize(imgPath, {
      user_defined_dpi: DPI,
      tessedit_pageseg_mode: String(psm),
      tessedit_char_whitelist: WHITELIST,
      preserve_interword_spaces: "1",
    })
  );
  let conf = data?.confidence;
  if ((conf === undefined || conf === null) && Array.isArray(data?.words) && data.words.length) {
    conf = data.words.reduce((s, w) => s + (w.confidence ?? 0), 0) / data.words.length;
  }
  return Number.isFinite(conf) ? conf : 0;
}

async function bestPagePSM(worker, imgPath) {
  let best = { psm: PAGE_PSMS[0], conf: 0 };
  for (const p of PAGE_PSMS) {
    const c = await pageConfidence(worker, imgPath, p);
    if (c > best.conf) best = { psm: p, conf: c };
  }
  return best;
}

/** ----- main ----- */
(async () => {
  const args = process.argv.slice(2);
  let files = [];
  if (args[0] === "--dir") {
    const dir = args[1];
    if (!dir || !fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) {
      process.stderr.write("Invalid directory\n"); process.exit(1);
    }
    files = fs.readdirSync(dir).map(f => path.join(dir, f)).filter(isImage);
  } else {
    files = args.filter(p => fs.existsSync(p) && isImage(p));
  }
  if (files.length === 0) { process.stderr.write("No image files found\n"); process.exit(1); }
  if (!fs.existsSync(TMP_DIR)) fs.mkdirSync(TMP_DIR);

  // load maps/overrides
  let psmMap = {};         try { if (fs.existsSync(PSM_MAP_PATH))  psmMap  = JSON.parse(fs.readFileSync(PSM_MAP_PATH,  "utf8")); } catch {}
  let psmOvr = {};         try { if (fs.existsSync(PSM_OVR_PATH))  psmOvr  = JSON.parse(fs.readFileSync(PSM_OVR_PATH,  "utf8")); } catch {}
  let prepOvr = {};        try { if (fs.existsSync(PREP_OVR_PATH)) prepOvr = JSON.parse(fs.readFileSync(PREP_OVR_PATH, "utf8")); } catch {}
  const beforePSM  = JSON.stringify(psmOvr);
  const beforePrep = JSON.stringify(prepOvr);

  // single worker for speed; no logger function (avoids DataCloneError)
  const worker = await withSilence(() => createWorker("eng"));
  try {
    // CSV header
    process.stdout.write("file,page_conf\n");

    let idx = 0;
    for (const src of files) {
      const base = path.basename(src);
      const prefix = prefixOf(base);

      // initial PSM: per-file override > template map > undefined (sweep later)
      let initPSM = psmOvr[base] ?? psmMap[prefix];

      // choose preprocessing: per-file override OR quick A/B test
      const softPath = path.join(TMP_DIR, `${Date.now()}-${idx}-soft-${base}.png`);
      const bwPath   = path.join(TMP_DIR, `${Date.now()}-${idx}-bw-${base}.png`);
      idx++;

      try {
        if (prepOvr[base] === "soft") {
          await prepSoft(src, softPath);
        } else if (prepOvr[base] === "bw") {
          await prepBW(src, bwPath);
        } else {
          // prepare both once
          await Promise.all([prepSoft(src, softPath), prepBW(src, bwPath)]);
        }

        // evaluate cached PSM (or provisional PSM=3) on the chosen/both preps
        let bestPath, bestConf, bestPrep;
        const evalPaths = prepOvr[base] ? [prepOvr[base] === "soft" ? softPath : bwPath] : [softPath, bwPath];

        // if no init PSM, start with 3
        const tryPSM = (initPSM !== undefined) ? initPSM : 3;

        // test one or both preps with tryPSM
        bestConf = -1;
        for (const p of evalPaths) {
          const c = await pageConfidence(worker, fs.existsSync(p) ? p : src, tryPSM);
          if (c > bestConf) {
            bestConf = c;
            bestPath = p;
            bestPrep = (p === softPath) ? "soft" : "bw";
          }
        }

        // if no init PSM yet (template had none), now that we know best prep, sweep PSMs
        if (initPSM === undefined) {
          const { psm: bestPSM, conf: swept } = await bestPagePSM(worker, bestPath);
          if (swept >= bestConf + MIN_GAIN) {
            bestConf = swept;
            initPSM = bestPSM;
            psmOvr[base] = initPSM; // persist per-file PSM
          } else {
            initPSM = tryPSM; // keep initial
          }
        }

        // safety net: if page is low, re-sweep PSMs on the best prep
        if (bestConf < THRESHOLD_RETRY) {
          const { psm: bestPSM, conf: swept } = await bestPagePSM(worker, bestPath);
          if (swept >= bestConf + MIN_GAIN) {
            bestConf = swept;
            initPSM = bestPSM;
            psmOvr[base] = initPSM; // persist rescue PSM
          }
        }

        // learn prep override if clear win AND we didn't already pin it
        if (!prepOvr[base]) {
          // compare other prep once with same PSM
          const otherPath = (bestPath === softPath) ? bwPath : softPath;
          if (fs.existsSync(otherPath)) {
            const otherConf = await pageConfidence(worker, otherPath, initPSM);
            if (bestConf >= otherConf + MIN_GAIN) {
              prepOvr[base] = bestPrep; // persist "soft" or "bw"
            }
          } else {
            // only one prep existed (from override) — nothing to learn
          }
        }

        process.stdout.write(`${base},${bestConf.toFixed(1)}\n`);
      } catch {
        process.stdout.write(`${path.basename(src)},0.0\n`);
      } finally {
        if (fs.existsSync(softPath)) fs.unlinkSync(softPath);
        if (fs.existsSync(bwPath))   fs.unlinkSync(bwPath);
      }
    }
  } finally {
    await worker.terminate();
  }

  // write overrides only if changed
  if (JSON.stringify(psmOvr) !== beforePSM)  fs.writeFileSync(PSM_OVR_PATH,  JSON.stringify(psmOvr,  null, 2), "utf8");
  if (JSON.stringify(prepOvr) !== beforePrep) fs.writeFileSync(PREP_OVR_PATH, JSON.stringify(prepOvr, null, 2), "utf8");
})();
