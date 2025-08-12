// ocr-batch-adaptive.js
// ESM: ensure "type":"module" in package.json
import fs from "fs";
import path from "path";
import sharp from "sharp";
import { createWorker } from "tesseract.js";

/** ----- config ----- */
const WIDTH = 2600;
const DPI = "600";
const PSMs = [3, 4, 6, 11]; // no OSD-triggering modes
const THRESHOLD_RETRY = 70; // if below, re-sweep PSMs for this file
const WHITELIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz€.$,:-/_()@ ";
const TMP_DIR = path.join(process.cwd(), "tmp");
const MAP_PATH = path.join(process.cwd(), "psm-map.json"); // your template->psm cache

/** ----- helpers ----- */
const isImage = (p) => /\.(png|jpe?g|bmp|tiff?|webp)$/i.test(p);
const prefixOf = (filename) => {
  const i = filename.indexOf("_");
  return i > 0 ? filename.slice(0, i) : "default";
};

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

// profile B: binarized (helps on some clean scans)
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

// Mute engine chatter while fn runs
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

async function recognizeConfidence(worker, imgPath, psm) {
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

async function bestPSM(worker, imgPath, list = PSMs) {
  let best = { psm: list[0], conf: 0 };
  for (const p of list) {
    const c = await recognizeConfidence(worker, imgPath, p);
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

  // load template->PSM cache
  let psmMap = {};
  try { if (fs.existsSync(MAP_PATH)) psmMap = JSON.parse(fs.readFileSync(MAP_PATH, "utf8")); } catch {}

  // single worker for speed; no logger function (avoids DataCloneError)
  const worker = await createWorker("eng");
  try {
    // CSV header
    process.stdout.write("file,confidence\n");
    let idx = 0;

    for (const src of files) {
      const base = path.basename(src);
      const prefix = prefixOf(base);
      const cachedPSM = psmMap[prefix] ?? 3;

      const softPath = path.join(TMP_DIR, `${Date.now()}-${idx}-soft-${base}.png`);
      const bwPath   = path.join(TMP_DIR, `${Date.now()}-${idx}-bw-${base}.png`);
      idx++;

      try {
        // preprocess both profiles
        await Promise.all([prepSoft(src, softPath), prepBW(src, bwPath)]);

        // run cached PSM on both; pick better
        const [cSoft, cBW] = await Promise.all([
          recognizeConfidence(worker, softPath, cachedPSM),
          recognizeConfidence(worker, bwPath, cachedPSM),
        ]);
        let bestConf = cSoft >= cBW ? cSoft : cBW;
        let bestPath = cSoft >= cBW ? softPath : bwPath;

        // safety net: if low, re-sweep PSMs on the better profile only
        if (bestConf < THRESHOLD_RETRY) {
          const { conf: sweptConf, psm: sweptPSM } = await bestPSM(worker, bestPath);
          if (sweptConf > bestConf + 1.5) { // require a real gain
            bestConf = sweptConf;
            // (optionally update per-template PSM here if you see consistent wins)
            // psmMap[prefix] = sweptPSM;
          }
        }

        process.stdout.write(`${base},${bestConf.toFixed(1)}\n`);
      } catch {
        process.stdout.write(`${base},0.0\n`);
      } finally {
        if (fs.existsSync(softPath)) fs.unlinkSync(softPath);
        if (fs.existsSync(bwPath)) fs.unlinkSync(bwPath);
      }
    }
  } finally {
    await worker.terminate();
  }

  // If you decide to persist PSM changes, uncomment write below:
  // fs.writeFileSync(MAP_PATH, JSON.stringify(psmMap, null, 2), "utf8");
})();
