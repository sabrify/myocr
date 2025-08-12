// ocr-batch-roi.js
import fs from "fs";
import path from "path";
import sharp from "sharp";
import { createWorker } from "tesseract.js";

/** ---- config ---- */
const WIDTH = 2600;
const DPI = "600";
const PAGE_PSMS = [3, 4, 6, 11]; // no OSD modes
const TMP_DIR = path.join(process.cwd(), "tmp");
const PSM_MAP_PATH = path.join(process.cwd(), "psm-map.json"); // optional
const ROI_MAP_PATH = path.join(process.cwd(), "roi-map.json"); // required for ROI
const IMAGE_RX = /\.(png|jpe?g|bmp|tiff?|webp)$/i;

/** ---- helpers ---- */
const isImage = (p) => IMAGE_RX.test(p);
const prefixOf = (filename) => {
  const i = filename.indexOf("_");
  return i > 0 ? filename.slice(0, i) : "default";
};

// silence Tesseract chatter (stderr + console) while fn runs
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

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

async function cropByPct(imgPath, boxPct) {
  const meta = await sharp(imgPath).metadata();
  const W = meta.width || 0, H = meta.height || 0;
  const left   = clamp(Math.round(W * (boxPct.left   ?? 0)), 0, Math.max(0, W-1));
  const top    = clamp(Math.round(H * (boxPct.top    ?? 0)), 0, Math.max(0, H-1));
  const width  = clamp(Math.round(W * (boxPct.width  ?? 1)), 1, Math.max(1, W - left));
  const height = clamp(Math.round(H * (boxPct.height ?? 1)), 1, Math.max(1, H - top));
  return sharp(imgPath).extract({ left, top, width, height }).toBuffer();
}

function roiParamsFor(fieldName) {
  const f = (fieldName || "").toLowerCase();
  // Defaults
  let psm = 7; // single line
  let whitelist = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz€.$,:-/_()@ ";
  let extras = { preserve_interword_spaces: "1" };

  if (/(total|amount|balance|vat|gross|net)/.test(f)) {
    whitelist = "0123456789€$.,:- ";
    extras.classify_bln_numeric_mode = "1";
  } else if (/(date|datum)/.test(f)) {
    whitelist = "0123456789./- ";
  } else if (/(inv|invoice).*?(no|id)|nr|nummer/.test(f)) {
    whitelist = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-/_";
  }
  return { psm, whitelist, extras };
}

async function ocrPageConf(worker, imgPath, psm) {
  const { data } = await withSilence(() =>
    worker.recognize(imgPath, {
      user_defined_dpi: DPI,
      tessedit_pageseg_mode: String(psm),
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
    const c = await ocrPageConf(worker, imgPath, p);
    if (c > best.conf) best = { psm: p, conf: c };
  }
  return best;
}

async function ocrROIConf(worker, imgPathOrBuf, fieldName) {
  const { psm, whitelist, extras } = roiParamsFor(fieldName);
  const { data } = await withSilence(() =>
    worker.recognize(imgPathOrBuf, {
      user_defined_dpi: DPI,
      tessedit_pageseg_mode: String(psm),
      tessedit_char_whitelist: whitelist,
      ...extras,
    })
  );
  // ROI conf: average of word confidences (fallback to overall)
  const ws = data?.words || [];
  const conf = ws.length
    ? ws.reduce((s, w) => s + (w.confidence ?? 0), 0) / ws.length
    : (data?.confidence ?? 0);
  return Number.isFinite(conf) ? conf : 0;
}

/** ---- main ---- */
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

  // Load optional PSM map
  let psmMap = {};
  if (fs.existsSync(PSM_MAP_PATH)) {
    try { psmMap = JSON.parse(fs.readFileSync(PSM_MAP_PATH, "utf8")); } catch {}
  }

  // Load ROI map (required for ROI columns)
  let roiMap = {};
  if (fs.existsSync(ROI_MAP_PATH)) {
    try { roiMap = JSON.parse(fs.readFileSync(ROI_MAP_PATH, "utf8")); } catch {}
  }
  // Union of all ROI field names across templates → determines CSV columns
  const roiFields = Array.from(
    new Set(
      Object.values(roiMap)
        .flatMap((obj) => Object.keys(obj || {}))
    )
  ).sort();

  if (!fs.existsSync(TMP_DIR)) fs.mkdirSync(TMP_DIR);

  // One worker reused for speed (no logger to avoid DataCloneError)
  const worker = await createWorker("eng");
  try {
    // CSV header
    const header = ["file", "page_conf", ...roiFields.map(f => `${f}_conf`)];
    process.stdout.write(header.join(",") + "\n");

    let idx = 0;
    for (const src of files) {
      const base = path.basename(src);
      const prefix = prefixOf(base);
      const clean = path.join(TMP_DIR, `${Date.now()}-${idx++}-${base}.png`);

      try {
        await preprocessSoft(src, clean);

        // Page confidence (use cached PSM if available; otherwise pick best)
        let pageConf = 0;
        const cachedPSM = psmMap[prefix];
        if (cachedPSM !== undefined) {
          pageConf = await ocrPageConf(worker, clean, cachedPSM);
        } else {
          const best = await bestPagePSM(worker, clean);
          pageConf = best.conf;
          // (optional) persist best.psm to psmMap here if you want to learn on the fly
        }

        // ROI confidences (only for fields defined for this prefix)
        const roiDefs = roiMap[prefix] || {};
        const roiConfs = {};
        for (const field of roiFields) {
          if (roiDefs[field]) {
            const buf = await cropByPct(clean, roiDefs[field]);
            roiConfs[field] = await ocrROIConf(worker, buf, field);
          } else {
            roiConfs[field] = ""; // blank for templates not defining this field
          }
        }

        // Write CSV line
        const row = [base, pageConf.toFixed(1), ...roiFields.map(f => {
          const v = roiConfs[f];
          return typeof v === "number" ? v.toFixed(1) : "";
        })];
        process.stdout.write(row.join(",") + "\n");
      } catch {
        const row = [base, "0.0", ...roiFields.map(() => "")];
        process.stdout.write(row.join(",") + "\n");
      } finally {
        if (fs.existsSync(clean)) fs.unlinkSync(clean);
      }
    }
  } finally {
    await worker.terminate();
  }
})();
