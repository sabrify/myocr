// ocr-batch-keyword-roi.js
// ESM: ensure "type":"module" in package.json
import fs from "fs";
import path from "path";
import sharp from "sharp";
import { createWorker } from "tesseract.js";

/** ---- config ---- */
const WIDTH = 2600;
const DPI = "600";
const PAGE_PSMS = [3, 4, 6, 11]; // avoid OSD modes
const WHITELIST_PAGE = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz€.$,:-/_()@ ";
const WHITELIST_NUM  = "0123456789€$.,:- ";
const WHITELIST_ID   = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-/_";
const TMP_DIR = path.join(process.cwd(), "tmp");
const PSM_MAP_PATH = path.join(process.cwd(), "psm-map.json");           // optional (template -> psm)
const PSM_OVR_PATH = path.join(process.cwd(), "psm-overrides.json");     // optional (filename -> psm)

const IMAGE_RX = /\.(png|jpe?g|bmp|tiff?|webp)$/i;

/** ---- helpers ---- */
const isImage = (p) => IMAGE_RX.test(p);
const prefixOf = (filename) => {
  const i = filename.indexOf("_");
  return i > 0 ? filename.slice(0, i) : "default";
};
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const clean = (s="") => s.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^a-z0-9€$#]/g, "");

// silence tesseract chatter (stderr + console) while fn runs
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

/** Preprocess (soft profile) */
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

/** Page confidence using a given PSM */
async function pageConfidence(worker, imgPath, psm) {
  const { data } = await withSilence(() =>
    worker.recognize(imgPath, {
      user_defined_dpi: DPI,
      tessedit_pageseg_mode: String(psm),
      tessedit_char_whitelist: WHITELIST_PAGE,
      preserve_interword_spaces: "1",
    })
  );
  let conf = data?.confidence;
  if ((conf === undefined || conf === null) && Array.isArray(data?.words) && data.words.length) {
    conf = data.words.reduce((s, w) => s + (w.confidence ?? 0), 0) / data.words.length;
  }
  return Number.isFinite(conf) ? conf : 0;
}

/** Best page PSM sweep */
async function bestPagePSM(worker, imgPath) {
  let best = { psm: PAGE_PSMS[0], conf: 0 };
  for (const p of PAGE_PSMS) {
    const c = await pageConfidence(worker, imgPath, p);
    if (c > best.conf) best = { psm: p, conf: c };
  }
  return best;
}

/** Get words with boxes from a TSV pass (PSM 4 is a solid default) */
async function getWords(worker, imgPath) {
  const { data } = await withSilence(() =>
    worker.recognize(imgPath, { user_defined_dpi: DPI, tessedit_pageseg_mode: "4" }, { tsv: true })
  );
  // Prefer data.words if available; fallback: parse TSV if needed
  if (Array.isArray(data?.words) && data.words.length) {
    return data.words.map(w => ({
      text: w.text || "",
      conf: w.confidence ?? 0,
      x0: w.bbox?.x0 ?? 0,
      y0: w.bbox?.y0 ?? 0,
      x1: w.bbox?.x1 ?? 0,
      y1: w.bbox?.y1 ?? 0,
      line: w.line || 0
    }));
  }
  // TSV fallback
  const tsv = data?.tsv || "";
  const out = [];
  if (typeof tsv === "string" && tsv.includes("\n")) {
    const lines = tsv.split("\n").slice(1);
    for (const line of lines) {
      if (!line.trim()) continue;
      const parts = line.split("\t");
      if (parts.length < 12 || parts[0] !== "5") continue; // word level
      out.push({
        text: parts[11] || "",
        conf: parseFloat(parts[10]) || 0,
        x0: parseFloat(parts[6]) || 0,
        y0: parseFloat(parts[7]) || 0,
        x1: (parseFloat(parts[6]) || 0) + (parseFloat(parts[8]) || 0),
        y1: (parseFloat(parts[7]) || 0) + (parseFloat(parts[9]) || 0),
        line: parseInt(parts[4] || "0", 10)
      });
    }
  }
  return out;
}

/** Crop percentage box from image */
async function cropByRect(imgPath, rect) {
  const meta = await sharp(imgPath).metadata();
  const W = meta.width || 0, H = meta.height || 0;
  const left = clamp(Math.round(rect.x0), 0, Math.max(0, W-1));
  const top  = clamp(Math.round(rect.y0), 0, Math.max(0, H-1));
  const width  = clamp(Math.round(rect.x1 - rect.x0), 1, Math.max(1, W - left));
  const height = clamp(Math.round(rect.y1 - rect.y0), 1, Math.max(1, H - top));
  return sharp(imgPath).extract({ left, top, width, height }).toBuffer();
}

/** Find ROI to the right of a label word on the same line */
function roiRightOf(word, imgW, pad = 10, vpad = 6, scaleH = 1.8) {
  const lineH = word.y1 - word.y0;
  return {
    x0: Math.min(word.x1 + pad, imgW - 1),
    y0: Math.max(word.y0 - vpad, 0),
    x1: imgW - pad,
    y1: word.y0 + Math.max(lineH * scaleH, lineH + 12)
  };
}

/** Choose candidate label words from TSV */
function pickLabel(words, labelSet) {
  // keep decent-confidence words; clean text for matching
  const matches = words
    .filter(w => (w.conf ?? 0) >= 30 && w.text && w.text.trim())
    .map(w => ({ ...w, key: clean(w.text) }))
    .filter(w => labelSet.some(l => w.key.includes(l)));
  if (matches.length === 0) return null;
  // Prefer the one lower on the page (totals often near bottom)
  return matches.sort((a, b) => (a.y0 - b.y0)).pop();
}

/** OCR buffer as single line with whitelist; return mean word confidence */
async function ocrLineConf(worker, buf, whitelist) {
  const { data } = await withSilence(() =>
    worker.recognize(buf, {
      user_defined_dpi: DPI,
      tessedit_pageseg_mode: "7",
      tessedit_char_whitelist: whitelist,
      preserve_interword_spaces: "1"
    })
  );
  const ws = data?.words || [];
  if (ws.length) {
    const mean = ws.reduce((s, w) => s + (w.confidence ?? 0), 0) / ws.length;
    return Number.isFinite(mean) ? mean : (data?.confidence ?? 0) || 0;
  }
  return (data?.confidence ?? 0) || 0;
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
  if (!fs.existsSync(TMP_DIR)) fs.mkdirSync(TMP_DIR);

  // optional: template PSM + per-file PSM overrides
  let psmMap = {};        try { if (fs.existsSync(PSM_MAP_PATH)) psmMap = JSON.parse(fs.readFileSync(PSM_MAP_PATH, "utf8")); } catch {}
  let psmOvr = {};        try { if (fs.existsSync(PSM_OVR_PATH)) psmOvr = JSON.parse(fs.readFileSync(PSM_OVR_PATH, "utf8")); } catch {}

  // one worker reused; DO NOT pass logger function (clone error)
  const worker = await withSilence(() => createWorker("eng"));
  try {
    process.stdout.write("file,page_conf,total_conf,invno_conf\n");
    let idx = 0;

    for (const src of files) {
      const base = path.basename(src);
      const prefix = prefixOf(base);
      const cleanPath = path.join(TMP_DIR, `${Date.now()}-${idx++}-${base}.png`);

      try {
        await preprocessSoft(src, cleanPath);

        // 1) PAGE CONF with cached or best PSM
        let psm = psmOvr[base] ?? psmMap[prefix];
        let pageConf;
        if (psm !== undefined) {
          pageConf = await pageConfidence(worker, cleanPath, psm);
        } else {
          const best = await bestPagePSM(worker, cleanPath);
          psm = best.psm;
          pageConf = best.conf;
        }

        // 2) TSV PASS to discover labels
        const meta = await sharp(cleanPath).metadata();
        const imgW = meta.width || 1;
        const words = await getWords(worker, cleanPath);

        // 3) TOTAL ROI
        const totalLabel = pickLabel(words, ["total", "amountdue", "balancedue", "grandtotal", "grossamount", "netamount", "amount"]);
        let totalConf = "";
        if (totalLabel) {
          const rect = roiRightOf(totalLabel, imgW);
          const buf = await cropByRect(cleanPath, rect);
          totalConf = (await ocrLineConf(worker, buf, WHITELIST_NUM)).toFixed(1);
        }

        // 4) INVOICE NO ROI
        // look for "invoice", optionally followed on same line by no/number/#; otherwise just "invoice"
        const invCandidates = words
          .filter(w => (w.conf ?? 0) >= 30)
          .map(w => ({ ...w, key: clean(w.text) }))
          .filter(w => w.key.includes("invoice"));
        let invWord = null;

        if (invCandidates.length) {
          // Prefer one near the top/left (invoice header)
          invWord = invCandidates.sort((a, b) => (a.y0 - b.y0) || (a.x0 - b.x0))[0];
        }
        let invNoConf = "";
        if (invWord) {
          const rect = roiRightOf(invWord, imgW, 8, 4, 1.6);
          const buf = await cropByRect(cleanPath, rect);
          invNoConf = (await ocrLineConf(worker, buf, WHITELIST_ID)).toFixed(1);
        }

        process.stdout.write(`${base},${pageConf.toFixed(1)},${totalConf},${invNoConf}\n`);
      } catch {
        process.stdout.write(`${base},0.0,,\n`);
      } finally {
        if (fs.existsSync(cleanPath)) fs.unlinkSync(cleanPath);
      }
    }
  } finally {
    await worker.terminate();
  }
})();
