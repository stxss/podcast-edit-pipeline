// Captions as Premiere graphics, straight from the Caption Lab (no subtitle track, no Upgrade to Graphic).
// Usage: node tq/caption_lab/premiere.mjs <short.json> [--width 2160 --height 3840] [--preview]
// 1. the .mogrt: writes the config for mogrt.jsx, which builds <out>/premiere/captions_<W>x<H>.mogrt inside the open
//    After Effects (premiere-mcp ae_execute_extendscript, nothing is launched) from the lab style: font, weight, size,
//    color, outline, shadow, letter spacing, word gap, line spacing, alignment, place, fade, blur, rise, ease,
//    one-by-one, highlight.
// 2. writes <out>/premiere/captions.json: one entry per caption {s, e, text, word_at:[...]} for the placement step in
//    Premiere, which puts one graphic per caption on a video track.
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { loadShort } from "./build.mjs";
const require = createRequire(import.meta.url);
const C = require("./captions.js");
const HERE = path.dirname(fileURLToPath(import.meta.url));
const fwd = (p) => path.resolve(p).replace(/\\/g, "/");

function arg(name, def) { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : def; }

// the After Effects side: writes <base>.cfg.jsx (`var CFG = {...};`). Run it in the open AE with premiere-mcp
// ae_execute_extendscript {code: <that file's text>, file: tq/caption_lab/mogrt.jsx}.
export function mogrtConfig({ style, W, H, refH, out, preview }) {
  const base = out.replace(/\.mogrt$/, "");
  const cfg = { style, W, H, ref_h: refH, out: fwd(out), name: "TQ Caption", preview };
  fs.writeFileSync(base + ".cfg.jsx", "var CFG = " + JSON.stringify(cfg) + ";\n");
  return { cfg: base + ".cfg.jsx", jsx: path.join(HERE, "mogrt.jsx") };
}

// captions -> what the placement step needs: times on the sequence, the text as shown (lines joined by \r),
// and when each later word is said, in seconds after the caption starts
export function placements(sh, style, words) {
  return C.chunk(words, style, sh).map(c => {
    const lines = [];
    for (const w of c.words) (lines[w.line] = lines[w.line] || []).push(w.t);
    const at = c.words.slice(1, 4).map(w => +Math.max(0, w.s - c.s).toFixed(3));
    return { key: c.key, s: c.s, e: c.e, text: lines.filter(Boolean).map(l => l.join(" ")).join("\r"), word_at: at };
  });
}

if (process.argv[1] && path.resolve(process.argv[1]).toLowerCase() === fileURLToPath(import.meta.url).toLowerCase()) {
  const sh = loadShort(process.argv[2]);
  const style = C.withDefaults(JSON.parse(fs.readFileSync(sh.style, "utf8")));
  const W = +arg("--width", 2160), H = +arg("--height", 3840);
  const outDir = path.join(sh.out, "premiere");
  fs.mkdirSync(outDir, { recursive: true });
  const words = JSON.parse(fs.readFileSync(sh.words, "utf8"));
  const caps = placements(sh, style, words);
  const mogrt = path.join(outDir, `captions_${W}x${H}.mogrt`);
  fs.writeFileSync(path.join(outDir, "captions.json"), JSON.stringify({ mogrt: fwd(mogrt), width: W, height: H, captions: caps }, null, 1));
  const preview = process.argv.includes("--preview") ? [[0.1, fwd(path.join(outDir, "prev_mid.png"))], [0.6, fwd(path.join(outDir, "prev_set.png"))]] : null;
  const rep = { captions: caps.length, json: path.join(outDir, "captions.json"), mogrt, ...mogrtConfig({ style, W, H, refH: sh.height, out: mogrt, preview }) };
  console.log(JSON.stringify(rep, null, 1));
}
