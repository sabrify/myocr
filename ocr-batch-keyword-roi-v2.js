// ocr-batch-keyword-roi-v2.js
import fs from "fs";
import path from "path";
import sharp from "sharp";
import { createWorker } from "tesseract.js";

/** ===== config ===== */
const WIDTH = 2600;
const DPI = "600";
const PAGE_PSMS = [3, 4, 6, 11]; // avoid OSD modes
const WHITELIST_PAGE = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz€.$,:-/_()@ ";
const WHITELIST_NUM  = "0123456789€$.,:- ";
const WHITELIST_ID   = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-/_";
const TMP_DIR = path.join(process.cwd(), "tmp");
const PSM_MAP_PATH = path.join(process.cwd(), "psm-map.json");          // optional
const PSM_OVR_PATH = path.join(process.cwd(), "psm-overrides.json");    // optional
const IMAGE_RX = /\.(png|jpe?g|bmp|tiff?|webp)$/i;

/** ===== global silence (stdout only for CSV) ===== */
process.stderr.write = () => true;
console.log = console.warn = console.error = () => {};

/** ===== helpers ===== */
const isImage = (p) => IMAGE_RX.test(p);
const prefixOf = (filename) => {
  const i = filename.indexOf("_");
  return i > 0 ? filename.slice(0, i) : "default";
};
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const stripDiacritics = (s) => s.normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
const normText = (s="") => stripDiacritics(s).toLowerCase();

/** Soft page preprocessing */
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

/** Page confidence for a PSM */
async function pageConfidence(worker, imgPath, psm) {
  const { data } = await worker.recognize(imgPath, {
    user_defined_dpi: DPI,
    tessedit_pageseg_mode: String(psm),
    tessedit_char_whitelist: WHITELIST_PAGE,
    preserve_interword_spaces: "1",
  });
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

/** Get word boxes via TSV (PSM=4). Returns array of {text, conf, x0,y0,x1,y1} */
async function getWords(worker, imgPath) {
  const { data } = await worker.recognize(imgPath, { user_defined_dpi: DPI, tessedit_pageseg_mode: "4" }, { tsv: true });
  if (Array.isArray(data?.words) && data.words.length) {
    return data.words.map(w => ({
      text: w.text || "",
      conf: w.confidence ?? 0,
      x0: w.bbox?.x0 ?? 0,
      y0: w.bbox?.y0 ?? 0,
      x1: w.bbox?.x1 ?? 0,
      y1: w.bbox?.y1 ?? 0
    }));
  }
  const tsv = data?.tsv || "";
  const out = [];
  if (typeof tsv === "string" && tsv.includes("\n")) {
    const lines = tsv.split("\n").slice(1);
    for (const line of lines) {
      if (!line.trim()) continue;
      const p = line.split("\t");
      if (p.length < 12 || p[0] !== "5") continue; // word level
      const left = parseFloat(p[6])||0, top = parseFloat(p[7])||0, width = parseFloat(p[8])||0, height = parseFloat(p[9])||0;
      out.push({
        text: p[11] || "",
        conf: parseFloat(p[10]) || 0,
        x0: left, y0: top, x1: left + width, y1: top + height
      });
    }
  }
  return out;
}

/** Group words into lines by vertical proximity */
function groupLines(words) {
  const W = words.filter(w => (w.conf??0) >= 30 && w.text && w.text.trim());
  W.sort((a,b) => a.y0 - b.y0 || a.x0 - b.x0);
  const lines = [];
  const vTol = 10; // px tolerance
  for (const w of W) {
    let placed = false;
    for (const L of lines) {
      const overlap = Math.min(L.y1, w.y1) - Math.max(L.y0, w.y0);
      const minH = Math.min(L.y1 - L.y0, w.y1 - w.y1);
      if (overlap > -vTol) { // roughly same row
        L.words.push(w);
        L.y0 = Math.min(L.y0, w.y0);
        L.y1 = Math.max(L.y1, w.y1);
        L.x0 = Math.min(L.x0, w.x0);
        L.x1 = Math.max(L.x1, w.x1);
        placed = true;
        break;
      }
    }
    if (!placed) lines.push({ words: [w], x0: w.x0, y0: w.y0, x1: w.x1, y1: w.y1 });
  }
  // finalize text
  for (const L of lines) {
    L.words.sort((a,b)=>a.x0-b.x0);
    L.text = L.words.map(w => w.text).join(" ").trim();
    L.norm = normText(L.text);
  }
  return lines;
}

/** ROI buffer from absolute rect */
async function cropRect(imgPath, rect) {
  const meta = await sharp(imgPath).metadata();
  const W = meta.width || 0, H = meta.height || 0;
  const left = clamp(Math.round(rect.x0), 0, Math.max(0, W-1));
  const top  = clamp(Math.round(rect.y0), 0, Math.max(0, H-1));
  const width  = clamp(Math.round(rect.x1 - rect.x0), 1, Math.max(1, W - left));
  const height = clamp(Math.round(rect.y1 - rect.y0), 1, Math.max(1, H - top));
  return sharp(imgPath).extract({ left, top, width, height })
    // light ROI polish
    .grayscale()
    .normalize()
    .toBuffer();
}

/** OCR single-line ROI; return mean word confidence (fallback to overall) */
async function ocrLineConf(worker, buf, whitelist) {
  const { data } = await worker.recognize(buf, {
    user_defined_dpi: DPI,
    tessedit_pageseg_mode: "7",
    tessedit_char_whitelist: whitelist,
    preserve_interword_spaces: "1"
  });
  const ws = data?.words || [];
  if (ws.length) {
    const mean = ws.reduce((s, w) => s + (w.confidence ?? 0), 0) / ws.length;
    return Number.isFinite(mean) ? mean : (data?.confidence ?? 0) || 0;
  }
  return (data?.confidence ?? 0) || 0;
}

/** Find TOTAL: bottom-most line containing 'total' (not 'subtotal', 'total tax'), then take numeric to its right (same or next line) */
function findTotalRect(lines, pageW) {
  const candidates = lines.filter(L => /(^|[^a-z])total([^a-z]|$)/.test(L.norm) && !/subtotal|totaltax|tax total/.test(L.norm));
  if (!candidates.length) return null;
  const L = candidates.sort((a,b)=>a.y0-b.y0).pop(); // bottom-most
  // words to right with numeric chars
  const rightWords = lines
    .filter(X => X.y0 <= L.y1 + 12 && X.y1 >= L.y0 - 12) // same row-ish
    .flatMap(X => X.words)
    .filter(w => w.x0 > L.x1 && /[0-9€$.,-]/.test(w.text));
  if (rightWords.length) {
    const x0 = Math.min(...rightWords.map(w=>w.x0));
    const x1 = Math.max(...rightWords.map(w=>w.x1));
    const y0 = Math.min(...rightWords.map(w=>w.y0)) - 4;
    const y1 = Math.max(...rightWords.map(w=>w.y1)) + 6;
    return { x0, y0, x1, y1 };
  }
  // else: take a band to the right of label
  const band = { x0: Math.min(L.x1 + 10, pageW - 1), y0: L.y0 - 6, x1: pageW - 10, y1: L.y1 + 12 };
  return band;
}

/** Find Invoice No: line containing 'invoice' and ('no'|'number'|'#'), then take right-side */
function findInvRect(lines, pageW) {
  const inv = lines.find(L => /(invoice[^a-z]{0,4}(no|number|#))|(\binv[^a-z]{0,2}(no|#))/.test(L.norm));
  if (!inv) {
    // fallback: just 'invoice' near top-left
    const alt = lines
      .filter(L => /\binvoice\b/.test(L.norm))
      .sort((a,b)=> (a.y0-b.y0) || (a.x0-b.x0))[0];
    if (!alt) return null;
    return { x0: Math.min(alt.x1 + 8, pageW - 1), y0: alt.y0 - 4, x1: pageW - 10, y1: alt.y1 + 10 };
  }
  return { x0: Math.min(inv.x1 + 8, pageW - 1), y0: inv.y0 - 4, x1: pageW - 10, y1: inv.y1 + 10 };
}

/** ===== main ===== */
(async () => {
  const args = process.argv.slice(2);
  let files = [];
  if (args[0] === "--dir") {
    const dir = args[1];
    if (!dir || !fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) process.exit(1);
    files = fs.readdirSync(dir).map(f => path.join(dir, f)).filter(isImage);
  } else {
    files = args.filter(p => fs.existsSync(p) && isImage(p));
  }
  if (files.length === 0) process.exit(1);
  if (!fs.existsSync(TMP_DIR)) fs.mkdirSync(TMP_DIR);

  // optional PSM maps/overrides
  let psmMap = {}; try { if (fs.existsSync(PSM_MAP_PATH)) psmMap = JSON.parse(fs.readFileSync(PSM_MAP_PATH, "utf8")); } catch {}
  let psmOvr = {}; try { if (fs.existsSync(PSM_OVR_PATH)) psmOvr = JSON.parse(fs.readFileSync(PSM_OVR_PATH, "utf8")); } catch {}

  const worker = await createWorker("eng"); // no logger (avoids clone error)
  try {
    process.stdout.write("file,page_conf,total_conf,invno_conf\n");

    let idx = 0;
    for (const src of files) {
      const base = path.basename(src);
      const prefix = prefixOf(base);
      const cleanPath = path.join(TMP_DIR, `${Date.now()}-${idx++}-${base}.png`);

      try {
        await preprocessSoft(src, cleanPath);

        // page conf from override/map/best
        let psm = psmOvr[base] ?? psmMap[prefix];
        let pageConf;
        if (psm !== undefined) pageConf = await pageConfidence(worker, cleanPath, psm);
        else { const best = await bestPagePSM(worker, cleanPath); psm = best.psm; pageConf = best.conf; }

        // TSV → lines
        const meta = await sharp(cleanPath).metadata();
        const words = await getWords(worker, cleanPath);
        const lines = groupLines(words);

        // TOTAL
        let totalConf = "";
        const tr = findTotalRect(lines, meta.width || 1);
        if (tr) {
          const buf = await cropRect(cleanPath, tr);
          const c = await ocrLineConf(worker, buf, WHITELIST_NUM);
          totalConf = c.toFixed(1);
        }

        // INVOICE NO
        let invNoConf = "";
        const ir = findInvRect(lines, meta.width || 1);
        if (ir) {
          const buf = await cropRect(cleanPath, ir);
          const c = await ocrLineConf(worker, buf, WHITELIST_ID);
          invNoConf = c.toFixed(1);
        }

        process.stdout.write(`${base},${pageConf.toFixed(1)},${totalConf},${invNoConf}\n`);
      } catch {
        process.stdout.write(`${path.basename(src)},0.0,,\n`);
      } finally {
        if (fs.existsSync(cleanPath)) fs.unlinkSync(cleanPath);
      }
    }
  } finally {
    await worker.terminate();
  }
})();
