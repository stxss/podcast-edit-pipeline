// Caption engine shared by the Caption Lab preview (browser) and build.mjs (writes the HyperFrames overlay).
// One file so the panel shows exactly what renders.
// words: [{w, s, e}] in timeline seconds. style: see DEFAULT_STYLE. short: {end, drop_from, hide:[[a,b],...], width, height,
//   caption_edits: {"<index of the caption's first word in words>": {s, e, t}}}  (in/out dragged on the lab's caption track;
//   t = the caption's text typed in the lab, "" = no caption there)
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.TQCaptions = factory();
})(typeof self !== "undefined" ? self : this, function () {
  const DEFAULT_STYLE = {
    // = the "Base" preset (Reset in the lab loads Base from the style folder; this is the fallback)
    font: "Inter", font_file: null, font_source: "bundled", font_favorites: [], weight: 800, size_pct: 6.2, color: "#FFFFFF",
    align: "left", across_pct: 12, down_pct: 62.5,
    words_max: 2, max_letters: 11, lines: 1, line_spacing: 1.1,
    case: "lower", punctuation: "hide", letter_spacing_em: -0.045, word_gap_em: 0.3,
    outline_px: 0, outline_color: "#000000", shadow: "soft", highlight: null,
    fade_s: 0.45, blur_px: 18, rise_px: 0, ease: "power1.out", word_in: "each",   // "each": a word appears when said; "together": the chunk at once
    pause_break_s: 0.35, hold_s: 0.6,
    palette: [], rules: [], examples: []
  };
  const SHADOWS = {
    none: "none",
    soft: "0 2px 6px rgba(0,0,0,0.45), 0 8px 28px rgba(0,0,0,0.5)",
    strong: "0 3px 0 rgba(0,0,0,0.55), 0 10px 32px rgba(0,0,0,0.8)"
  };
  const withDefaults = (st) => Object.assign({}, DEFAULT_STYLE, st || {});

  function cleanWord(t, st) {
    let x = t.trim();
    if (st.punctuation === "hide") x = x.replace(/[.,?!;:]+$/, "").replace(/^["“”]+|["“”]+$/g, "");
    if (st.case === "lower") x = x.toLowerCase();
    else if (st.case === "upper") x = x.toUpperCase();
    return x;
  }

  // words -> [{s, e, words:[{t, s, e, line}]}]
  function chunk(rawWords, styleIn, short) {
    const st = withDefaults(styleIn), hide = short.hide || [], END = short.end;
    const dropFrom = short.drop_from != null ? short.drop_from : Infinity;
    const inHide = (s) => hide.some(([a, b]) => a <= s && s < b);
    const ws = [];
    rawWords.forEach((w0, i) => {
      if (w0.s >= dropFrom) return;
      let w = { t: w0.w.trim(), s: w0.s, e: w0.e, i };
      for (const [a, b] of hide) if (b - 0.3 <= w.s && w.s < b) w = { t: w.t, s: b, e: Math.max(w.e, b + 0.05), i };  // said just before a hidden stretch ends: show from its end
      if (inHide(w.s)) return;
      if (ws.length && /^[%\-]/.test(w.t)) { ws[ws.length - 1].t += w.t; ws[ws.length - 1].e = w.e; return; }  // "50" "%" / "K" "-shaped"
      ws.push(w);
    });
    const perLine = Math.max(1, st.max_letters), maxLines = Math.max(1, st.lines);
    const chunks = []; let cur = null;
    const lineLen = (c) => c.words.filter(x => x.line === c.lines - 1).map(x => x.t.length).reduce((a, b) => a + b + 1, -1);
    for (const w of ws) {
      const t = cleanWord(w.t, st); if (!t) continue;
      const word = { t, s: w.s, e: w.e, line: 0, raw: w.t, i: w.i };
      if (cur) {
        const prev = cur.words[cur.words.length - 1];
        let brk = cur.words.length >= st.words_max || w.s - prev.e > st.pause_break_s || /[.?!,;:]$/.test(prev.raw);
        if (!brk) {
          const fits = lineLen(cur) + 1 + t.length <= perLine;
          if (!fits) { if (cur.lines < maxLines) { word.line = cur.lines; cur.lines += 1; } else brk = true; }
          else word.line = cur.lines - 1;
        }
        if (brk) { chunks.push(cur); cur = null; }
      }
      if (!cur) { cur = { words: [], lines: 1 }; word.line = 0; }
      cur.words.push(word);
    }
    if (cur) chunks.push(cur);
    // automatic in/out, then the editor's dragged in/out (caption_edits, keyed by the first word's index) on top
    const edits = short.caption_edits || {}, hideEnd = (s) => { let e = END; for (const [a] of hide) if (a > s) e = Math.min(e, a); return e; };
    const tmp = chunks.map((c, k) => {
      const s0 = c.words[0].s, nxt = k + 1 < chunks.length ? chunks[k + 1].words[0].s : END;
      const e0 = Math.min(nxt, c.words[c.words.length - 1].e + st.hold_s, hideEnd(s0));
      const key = String(c.words[0].i), ed = edits[key] || {};
      return { c, key, auto: { s: s0, e: e0 }, s: ed.s != null ? ed.s : s0, e: ed.e != null ? ed.e : e0, edited: ed.s != null || ed.e != null, t: ed.t };
    });
    for (let k = 0; k < tmp.length; k++) {   // never overlap the next caption, a hidden stretch or the end
      const x = tmp[k]; x.s = Math.max(0, x.s); x.e = Math.min(x.e, hideEnd(x.s), END);
      if (k + 1 < tmp.length) x.e = Math.min(x.e, tmp[k + 1].s);
    }
    const r3 = (v) => +v.toFixed(3);
    return tmp.filter(x => x.e - x.s >= 0.1 && x.t !== "").map(x => {
      const ow = x.c.words, auto_t = ow.map(w => w.t).join(" ");
      let words = ow.map(({ t, s, e, line }) => ({ t, s, e, line })), lines = x.c.lines;
      if (x.t != null) words = retext(x.t, ow, st), lines = Math.max(...words.map(w => w.line)) + 1;
      return { s: r3(x.s), e: r3(x.e), key: x.key, auto: { s: r3(x.auto.s), e: r3(x.auto.e) }, edited: x.edited,
               text_edited: x.t != null, auto_t, lines, words };
    }).filter(c => c.words.length);
  }

  // typed text for one caption -> words with times: same word count = the said words' times, otherwise spread evenly
  // from the first said word to the last; wrapped to the style's letters per line / lines
  function retext(text, ow, st) {
    const ts = text.split(/\s+/).map(t => cleanWord(t, st)).filter(Boolean), n = ts.length;
    const a = ow[0], b = ow[ow.length - 1], perLine = Math.max(1, st.max_letters), maxLines = Math.max(1, st.lines);
    let line = 0, len = -1;
    return ts.map((t, j) => {
      if (len >= 0 && len + 1 + t.length > perLine && line < maxLines - 1) { line += 1; len = -1; }
      len = len < 0 ? t.length : len + 1 + t.length;
      const same = n === ow.length, f = n > 1 ? j / (n - 1) : 0;
      return { t, s: same ? ow[j].s : a.s + (b.s - a.s) * f, e: same ? ow[j].e : (n > 1 ? a.e + (b.e - a.e) * f : b.e), line };
    });
  }

  function fontFace(st, fontUrlBase) {
    if (!st.font_file) return "";
    return `@font-face { font-family:"${st.font}"; src:url('${(fontUrlBase || "assets/fonts/") + st.font_file}'); font-weight:100 900; }\n`;
  }

  // align: left | center | right | justify. across_pct is measured from the aligned edge:
  //   left/justify = margin from the left edge, right = margin from the right edge, center = offset from the middle (+ = right)
  function css(styleIn, short, scope, fontUrlBase) {
    const st = withDefaults(styleIn), W = short.width, H = short.height, P = scope || "";
    const px = (H * st.size_pct / 100).toFixed(1), y = (H * st.down_pct / 100).toFixed(1), a = st.align;
    const pos = a === "center" ? `left:${(W / 2 + W * st.across_pct / 100).toFixed(1)}px; transform:translateX(-50%);`
              : a === "right" ? `right:${(W * st.across_pct / 100).toFixed(1)}px;`
              : `left:${(W * st.across_pct / 100).toFixed(1)}px;`;
    const items = a === "center" ? "center" : a === "right" ? "end" : a === "justify" ? "stretch" : "start";
    const jc = a === "justify" ? "space-between" : a === "center" ? "center" : a === "right" ? "flex-end" : "flex-start";
    const stroke = st.outline_px > 0 ? `-webkit-text-stroke:${st.outline_px}px ${st.outline_color}; paint-order:stroke fill;` : "";
    return fontFace(st, fontUrlBase) +
      `${P} .cap { position:absolute; top:${y}px; ${pos} }
` +
      `${P} .ln { display:inline-grid; justify-items:${items}; font-family:"${st.font}", Inter, Arial, sans-serif; font-size:${px}px; font-weight:${st.weight}; color:${st.color};
` +
      `   letter-spacing:${st.letter_spacing_em}em; line-height:${st.line_spacing}; white-space:nowrap;
` +
      `   text-shadow:${SHADOWS[st.shadow] || SHADOWS.soft}; ${stroke} }
` +
      // each line is a row; the word gap is its own setting (letter spacing doesn't squeeze it); justify spreads short lines to the widest
      `${P} .lr { display:flex; justify-content:${jc}; column-gap:${st.word_gap_em}em; }
` +
      `${P} .wd { display:inline-block; }
`;
  }

  const esc = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // static markup: each chunk is a timed clip; words sit in their final places from the start (nothing moves)
  function html(chunks, clipAttrs) {
    return chunks.map((c, k) => {
      const rows = [];
      c.words.forEach((w, j) => { (rows[w.line] = rows[w.line] || []).push(`<span id="w${k}_${j}" class="wd">${esc(w.t)}</span>`); });
      const inner = rows.filter(Boolean).map(r => `<div class="lr">${r.join("")}</div>`).join("");
      const attrs = clipAttrs ? ` class="clip cap" data-start="${c.s}" data-duration="${+(c.e - c.s).toFixed(3)}" data-track-index="1"` : ` class="cap" data-s="${c.s}" data-e="${c.e}"`;
      return `<div id="c${k}"${attrs}><div class="ln">${inner}</div></div>`;
    }).join("\n");
  }

  // GSAP: each word fades in with a blur (and optional rise) at its time; the chunk's place never changes
  function timeline(gsap, chunks, styleIn, q) {
    const st = withDefaults(styleIn), a = gsap.timeline({ paused: true }), sel = q || ((s) => s);
    chunks.forEach((c, k) => {
      c.words.forEach((w, j) => {
        // the first word comes in at the caption's in point (so a dragged-earlier in shows it sooner); the rest when said
        const id = sel(`#w${k}_${j}`), at = st.word_in === "together" || j === 0 ? c.s : Math.max(w.s, c.s);
        a.set(id, { opacity: 0 }, 0);
        a.fromTo(id, { opacity: 0, filter: `blur(${st.blur_px}px)`, y: st.rise_px },
          { opacity: 1, filter: "blur(0px)", y: 0, duration: st.fade_s, ease: st.ease || "power1.out", immediateRender: false }, at);
        if (st.highlight) {
          a.set(id, { color: st.highlight }, Math.max(w.s, c.s));
          const nx = c.words[j + 1]; if (nx) a.set(id, { color: st.color }, nx.s);
        }
      });
    });
    return a;
  }

  return { DEFAULT_STYLE, SHADOWS, withDefaults, chunk, css, html, timeline };
});
