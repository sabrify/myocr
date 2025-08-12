// ocr-batch-psm-overrides.js
// ESM: ensure "type":"module" in package.json
import fs from "fs";
import path from "path";
import sharp from "sharp";
import { createWorker } from "tesseract.js";

/** ----- config ----- */
const WIDTH = 2600;
const DPI = "600";
const PAGE_PSMS = [3, 4, 6, 11];     // no OSD-triggering modes
const THRESHOLD_RETRY = 70;          // if below, re-sweep PSMs for this file
const MIN_GAIN = 2;                  // require at least this many points better to keep override
const WHITELIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz€.$,:-/_()@ ";

const TMP_DIR = path.join(process.cwd(), "tmp");
const PSM_MAP_PATH = path.join(process.cwd(), "psm-map.json");         // template -> psm
const PSM_OVR_PATH = path.join(process.cwd(), "psm-overrides.json");   // filename -> psm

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

async function preprocessSoft(inputPath, outputPath) {
  await sharp(inputPath)
    .resize({ width: WIDTH, withoutEnlargement: true, kernel: sharp.kernel.lanczos3 })
    .grayscale()
    .normalize()
    .gamma(1.15)
    .sharpen({ sigma: 0.8 })
    .trim()
    .rotate()
    .toFile(outputPath);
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

  // load template map and per-file overrides (if present)
  let psmMap = {};
  try { if (fs.existsSync(PSM_MAP_PATH)) psmMap = JSON.parse(fs.readFileSync(PSM_MAP_PATH, "utf8")); } catch {}
  let overrides = {};
  try { if (fs.existsSync(PSM_OVR_PATH)) overrides = JSON.parse(fs.readFileSync(PSM_OVR_PATH, "utf8")); } catch {}
  const overridesBefore = JSON.stringify(overrides);

  const worker = await withSilence(() => createWorker("eng")); // silence creation too
  try {
    process.stdout.write("file,page_conf\n");
    let idx = 0;

    for (const src of files) {
      const base = path.basename(src);
      const prefix = prefixOf(base);
      const clean = path.join(TMP_DIR, `${Date.now()}-${idx++}-${base}.png`);

      try {
        await preprocessSoft(src, clean);

        // choose initial PSM: per-file override > template map > best-of-sweep
        let initPSM = overrides[base] ?? psmMap[prefix];
        let conf, usedPSM;

        if (initPSM !== undefined) {
          usedPSM = initPSM;
          conf = await pageConfidence(worker, clean, usedPSM);
        } else {
          const best = await bestPagePSM(worker, clean);
          usedPSM = best.psm;
          conf = best.conf;
        }

        // safety net: if low, try a quick re-sweep and keep only if clear gain
        if (conf < THRESHOLD_RETRY) {
          const best = await bestPagePSM(worker, clean);
          if (best.conf >= conf + MIN_GAIN) {
            conf = best.conf;
            usedPSM = best.psm;
            overrides[base] = usedPSM; // persist per-file winner
          }
        }

        process.stdout.write(`${base},${conf.toFixed(1)}\n`);
      } catch {
        process.stdout.write(`${path.basename(src)},0.0\n`);
      } finally {
        if (fs.existsSync(clean)) fs.unlinkSync(clean);
      }
    }
  } finally {
    await worker.terminate();
  }

  // write overrides file only if changed
  if (JSON.stringify(overrides) !== overridesBefore) {
    fs.writeFileSync(PSM_OVR_PATH, JSON.stringify(overrides, null, 2), "utf8");
  }
})();
