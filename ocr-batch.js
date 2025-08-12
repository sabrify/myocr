// ocr-batch.js
import fs from "fs";
import path from "path";
import sharp from "sharp";
import { createWorker } from "tesseract.js";

/** ---------- config ---------- */
const WIDTH = 2600; // upscale for small/compressed scans
// IMPORTANT: no OSD PSMs here (avoid 1 and 12)
const PSMs = [3, 4, 6, 11]; // auto(no OSD), single column, single block, sparse
const DPI = "600";
const WHITELIST =
  "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz€.$,:-/_()@ ";
const TMP_DIR = path.join(process.cwd(), "tmp");

/** ---------- utils ---------- */
const isImage = (p) => /\.(png|jpe?g|bmp|tiff?|webp)$/i.test(p);

async function preprocessImage(inputPath, outputPath) {
  await sharp(inputPath)
    .resize({
      width: WIDTH,
      withoutEnlargement: true,
      kernel: sharp.kernel.lanczos3,
    })
    .grayscale()
    .normalize()
    .gamma(1.15)
    .sharpen({ sigma: 0.8 })
    .trim()
    .rotate()
    .toFile(outputPath);
}

// Mute engine noise (stderr + console) while fn runs
async function withSilence(fn) {
  const oldErr = process.stderr.write;
  const oldLog = console.log,
    oldWarn = console.warn,
    oldError = console.error;
  process.stderr.write = () => true;
  console.log = () => {};
  console.warn = () => {};
  console.error = () => {};
  try {
    return await fn();
  } finally {
    process.stderr.write = oldErr;
    console.log = oldLog;
    console.warn = oldWarn;
    console.error = oldError;
  }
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
  if (
    (conf === undefined || conf === null) &&
    Array.isArray(data?.words) &&
    data.words.length
  ) {
    const sum = data.words.reduce((s, w) => s + (w.confidence ?? 0), 0);
    conf = sum / data.words.length;
  }
  return Number.isFinite(conf) ? conf : 0;
}

async function bestConfidence(worker, imgPath) {
  let best = 0;
  for (const psm of PSMs) {
    const c = await recognizeConfidence(worker, imgPath, psm);
    if (c > best) best = c;
  }
  return best;
}

/** ---------- main ---------- */
(async () => {
  const args = process.argv.slice(2);
  if (args.length === 0) {
    process.stderr.write(
      "Usage:\n  node ocr-batch.js --dir ./images\n  node ocr-batch.js img1.jpg img2.png\n"
    );
    process.exit(1);
  }

  let files = [];
  if (args[0] === "--dir") {
    const dir = args[1];
    if (!dir || !fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) {
      process.stderr.write(`Invalid directory: ${dir}\n`);
      process.exit(1);
    }
    files = fs
      .readdirSync(dir)
      .map((f) => path.join(dir, f))
      .filter(isImage);
  } else {
    files = args.filter((p) => fs.existsSync(p) && isImage(p));
  }

  if (files.length === 0) {
    process.stderr.write("No image files found.\n");
    process.exit(1);
  }

  if (!fs.existsSync(TMP_DIR)) fs.mkdirSync(TMP_DIR);

  // No logger passed (avoids DataCloneError)
  const worker = await createWorker("eng", {
    langPath: "https://tessdata.projectnaptha.com/4.0.0_best",
  });

  try {
    // CSV header
    process.stdout.write("file,confidence\n");

    let idx = 0;
    for (const src of files) {
      const base = path.basename(src);
      const clean = path.join(TMP_DIR, `${Date.now()}-${idx++}-${base}.png`);
      try {
        await preprocessImage(src, clean);
        const conf = await bestConfidence(worker, clean);
        process.stdout.write(`${base},${conf.toFixed(1)}\n`);
      } catch {
        process.stdout.write(`${base},0.0\n`);
      } finally {
        if (fs.existsSync(clean)) fs.unlinkSync(clean);
      }
    }
  } finally {
    await worker.terminate();
  }
})();
