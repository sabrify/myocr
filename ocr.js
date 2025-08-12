// ocr.js
import fs from "fs";
import path from "path";
import sharp from "sharp";
import { createWorker } from "tesseract.js";

/** Softer preprocessing: no hard threshold, more pixels */
async function preprocessImage(inputPath, outputPath) {
  await sharp(inputPath)
    .resize({
      width: 2600,
      withoutEnlargement: true,
      kernel: sharp.kernel.lanczos3,
    })
    .grayscale()
    .normalize()
    .gamma(1.15)
    .sharpen({ sigma: 0.8 }) // gentle
    .trim()
    .rotate()
    .toFile(outputPath);
}

/** Recognize with a given PSM; return numeric confidence */
async function recognizeConfidence(worker, imgPath, psm) {
  const { data } = await worker.recognize(imgPath, {
    user_defined_dpi: "600",
    tessedit_pageseg_mode: String(psm),
    tessedit_char_whitelist:
      "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz€.$,:-/_()@ ",
    preserve_interword_spaces: "1",
  });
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

/** CLI: preprocess once, sweep PSMs, print only the best confidence */
(async () => {
  const input = process.argv[2];
  if (!input || !fs.existsSync(input)) {
    process.stdout.write("0\n");
    process.exit(input ? 1 : 0);
  }

  const tmp = path.join(process.cwd(), "tmp");
  if (!fs.existsSync(tmp)) fs.mkdirSync(tmp);
  const clean = path.join(tmp, "clean.png");

  try {
    await preprocessImage(input, clean);

    const worker = await createWorker("eng+osd+deu", 3, { logger: () => {} }); // silent
    try {
      const PSMs = [1, 3, 4, 6, 11, 12]; // auto/osd, auto, single column, single block, sparse, sparse+osd
      let best = 0;
      for (const p of PSMs) {
        const c = await recognizeConfidence(worker, clean, p);
        if (c > best) best = c;
      }
      process.stdout.write(`${best.toFixed(1)}\n`);
    } finally {
      await worker.terminate();
    }
  } catch {
    process.stdout.write("0\n");
    process.exitCode = 1;
  } finally {
    if (fs.existsSync(clean)) fs.unlinkSync(clean);
  }
})();
