// ocr-batch-compare.js  (ESM; package.json needs "type":"module")
import fs from "fs";
import path from "path";
import sharp from "sharp";
import { createWorker } from "tesseract.js";

/** ---------- config ---------- */
const WIDTH = 2600;
const PSMs = [3, 4, 6, 11];               // avoid OSD-triggering modes
const DPI = "600";
const WHITELIST =
  "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz€.$,:-/_()@ ";
const TMP_DIR = path.join(process.cwd(), "tmp");

// Try three model setups
const MODELS = [
  { name: "default_eng", lang: "eng", opts: {} },
  { name: "best_eng",    lang: "eng", opts: { langPath: "https://tessdata.projectnaptha.com/4.0.0_best/" } },
  { name: "best_eng+deu",lang: "eng+deu", opts: { langPath: "https://tessdata.projectnaptha.com/4.0.0_best/" } },
];

/** ---------- helpers ---------- */
const isImage = (p) => /\.(png|jpe?g|bmp|tiff?|webp)$/i.test(p);

async function preprocessImage(inputPath, outputPath) {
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

async function confForPSM(worker, imgPath, psm) {
  const { data } = await worker.recognize(imgPath, {
    user_defined_dpi: DPI,
    tessedit_pageseg_mode: String(psm),
    tessedit_char_whitelist: WHITELIST,
    preserve_interword_spaces: "1",
  });
  let conf = data?.confidence;
  if ((conf === undefined || conf === null) && Array.isArray(data?.words) && data.words.length) {
    conf = data.words.reduce((s, w) => s + (w.confidence ?? 0), 0) / data.words.length;
  }
  return Number.isFinite(conf) ? conf : 0;
}

async function bestConf(worker, imgPath) {
  let best = 0;
  for (const p of PSMs) {
    const c = await confForPSM(worker, imgPath, p);
    if (c > best) best = c;
  }
  return best;
}

/** ---------- main ---------- */
(async () => {
  const args = process.argv.slice(2);
  let files = [];
  if (args[0] === "--dir") {
    const dir = args[1];
    if (!dir || !fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) {
      console.error("Invalid directory"); process.exit(1);
    }
    files = fs.readdirSync(dir).map(f => path.join(dir, f)).filter(isImage);
  } else {
    files = args.filter(p => fs.existsSync(p) && isImage(p));
  }
  if (files.length === 0) { console.error("No images"); process.exit(1); }
  if (!fs.existsSync(TMP_DIR)) fs.mkdirSync(TMP_DIR);

  // CSV header
  process.stdout.write("file,default_eng,best_eng,best_eng+deu,win\n");

  for (const src of files) {
    const base = path.basename(src);
    const clean = path.join(TMP_DIR, `${Date.now()}-${base}.png`);
    try {
      await preprocessImage(src, clean);

      const scores = {};
      for (const m of MODELS) {
        // IMPORTANT: no logger function (avoids DataCloneError)
        const worker = await createWorker(m.lang, m.opts);
        try {
          scores[m.name] = await bestConf(worker, clean);
        } finally {
          await worker.terminate();
        }
      }

      const arr = Object.entries(scores);
      const winner = arr.reduce((a, b) => (b[1] > a[1] ? b : a));
      process.stdout.write(
        `${base},${scores.default_eng?.toFixed(1) ?? "0.0"},${scores.best_eng?.toFixed(1) ?? "0.0"},${scores["best_eng+deu"]?.toFixed(1) ?? "0.0"},${winner[0]}\n`
      );
    } catch {
      process.stdout.write(`${base},0.0,0.0,0.0,default_eng\n`);
    } finally {
      if (fs.existsSync(clean)) fs.unlinkSync(clean);
    }
  }
})();
