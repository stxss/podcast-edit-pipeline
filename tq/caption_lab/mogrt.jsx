// After Effects script: builds the caption Motion Graphics Template (.mogrt) from the Caption Lab style, so Premiere gets
// real graphic captions (editable text, sliders for the animation) instead of a rendered overlay.
// Runs inside the After Effects that is already open (premiere-mcp ae_execute_extendscript with file = this, code = the
// `var CFG = {...};` that tq/caption_lab/premiere.mjs writes). It adds one comp to the open project, exports the .mogrt
// and removes the comp again: it never closes, saves or replaces the editor's project.
// CFG: {style (lab style, defaults filled), W, H (sequence size), ref_h (the lab frame height the style's px values are for),
//       out (.mogrt path), result (json path, optional), name, keep (leave the comp in the project), preview: [[t, png], ...]}
// One caption = one graphic. Exposed in Premiere's Essential Graphics: Text, Position, Word 2/3/4 at (s after the caption
// starts, when each word is said), One by one (each word fades in when said), Fade (s), Blur, Rise, Highlight on/color.
(function () {
  var res = { ok: false, log: [] };
  function out() { if (!CFG.result) return; var f = new File(CFG.result); f.encoding = "UTF-8"; f.open("w"); f.write(res.toSource ? res.toSource() : String(res)); f.close(); }
  try {
    var st = CFG.style, W = CFG.W, H = CFG.H, k = H / (CFG.ref_h || 1920);
    var size = H * st.size_pct / 100;
    function hex(h) { h = h.replace("#", ""); return [parseInt(h.substr(0, 2), 16) / 255, parseInt(h.substr(2, 2), 16) / 255, parseInt(h.substr(4, 2), 16) / 255]; }
    // the font: family + weight -> a style name AE knows
    var WN = { 100: "Thin", 200: "ExtraLight", 300: "Light", 400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold", 800: "ExtraBold", 900: "Black" };
    var fonts = app.fonts.getFontsByFamilyNameAndStyleName(st.font, WN[st.weight] || "Regular");
    if (!fonts.length) fonts = app.fonts.getFontsByFamilyNameAndStyleName(st.font, "Regular");
    if (!fonts.length) throw new Error("font not installed: " + st.font + " " + (WN[st.weight] || ""));
    var ps = fonts[0].postScriptName; res.font = ps;

    app.beginUndoGroup("TQ caption template");
    if (!app.project) app.newProject();
    for (var it = app.project.numItems; it >= 1; it--) {   // a comp left by an earlier run of this script
      var ii = app.project.item(it); if (ii instanceof CompItem && ii.comment === "tq-caption-builder") ii.remove();
    }
    var comp = app.project.items.addComp(CFG.name, W, H, 1, 10, 30);
    comp.comment = "tq-caption-builder";

    function style(td, txt) {
      td.resetCharStyle(); td.resetParagraphStyle();
      td.text = txt; td.font = ps; td.fontSize = size; td.applyFill = true; td.fillColor = hex(st.color);
      td.tracking = Math.round(st.letter_spacing_em * 1000);
      td.autoLeading = false; td.leading = size * st.line_spacing;
      if (st.outline_px > 0) { td.applyStroke = true; td.strokeColor = hex(st.outline_color); td.strokeWidth = st.outline_px * 2 * k; td.strokeOverFill = false; }
      else td.applyStroke = false;
      var J = { left: ParagraphJustification.LEFT_JUSTIFY, right: ParagraphJustification.RIGHT_JUSTIFY, center: ParagraphJustification.CENTER_JUSTIFY, justify: ParagraphJustification.LEFT_JUSTIFY };
      td.justification = J[st.align] || J.left;
      return td;
    }
    function textLayer(txt) {
      var L = comp.layers.addText(txt), p = L.property("ADBE Text Properties").property("ADBE Text Document");
      p.setValue(style(p.value, txt)); return L;
    }
    // word gap: the lab puts word_gap_em between words (no space glyph). Here a space carries it: measure what a space
    // gives with this font and tracking, add the rest as extra tracking on spaces only.
    var m1 = textLayer("aa"), m2 = textLayer("a a");
    var spaceW = m2.sourceRectAtTime(0, false).width - m1.sourceRectAtTime(0, false).width;
    var extraTrk = Math.round(st.word_gap_em * size - spaceW);   // a text animator's Tracking Amount is in pixels (measured)
    res.space_px = spaceW; res.extra_tracking = extraTrk;
    m1.remove(); m2.remove();

    var L = textLayer("caption");
    L.name = "Caption";
    // place: CSS top of the line box -> first baseline (Inter: ascender 0.96875, descender 0.2421875 em)
    var top = H * st.down_pct / 100, base = top + ((st.line_spacing - 1.2109375) / 2 + 0.96875) * size;
    var x = W * st.across_pct / 100;   // left / justify (ExtendScript gets chained ?: wrong, so if/else)
    if (st.align === "center") x = W / 2 + W * st.across_pct / 100;
    else if (st.align === "right") x = W - W * st.across_pct / 100;
    L.property("ADBE Transform Group").property("ADBE Position").setValue([x, base]);

    // controls
    var fx = L.property("ADBE Effect Parade");
    function slider(name, v) { var e = fx.addProperty("ADBE Slider Control"); e.name = name; e.property(1).setValue(v); return e; }
    function check(name, v) { var e = fx.addProperty("ADBE Checkbox Control"); e.name = name; e.property(1).setValue(v ? 1 : 0); return e; }
    var sW2 = slider("Word 2 at", 0), sW3 = slider("Word 3 at", 0), sW4 = slider("Word 4 at", 0);
    var cEach = check("One by one", st.word_in !== "together");
    var sFade = slider("Fade", st.fade_s), sBlur = slider("Blur", st.blur_px * k), sRise = slider("Rise", st.rise_px * k);
    var cHi = check("Highlight on", !!st.highlight);
    var eHc = fx.addProperty("ADBE Color Control"); eHc.name = "Highlight color"; eHc.property(1).setValue(hex(st.highlight || "#F5D90A").concat([1]));
    // soft/strong shadow = the lab's two CSS text-shadows, as two Drop Shadows (sizes scaled to this frame)
    var SH = { soft: [[2, 6, 0.45], [8, 28, 0.5]], strong: [[3, 0, 0.55], [10, 32, 0.8]], none: [] }[st.shadow] || [];
    for (var s = 0; s < SH.length; s++) {
      var d = fx.addProperty("ADBE Drop Shadow");
      d.property(1).setValue([0, 0, 0, 1]);
      var op = d.property(2); op.setValue(op.maxValue > 100 ? SH[s][2] * 255 : SH[s][2] * 100);
      d.property(3).setValue(180); d.property(4).setValue(SH[s][0] * k); d.property(5).setValue(SH[s][1] * k);
    }

    // time each word is said (s from the caption start), word 1 = 0, words past 4 go with word 4
    var WT = 'function wt(i){ if(i<=1) return 0; return thisLayer.effect("Word "+Math.min(i,4)+" at")(1).value; }\n';
    var POW = { "power1.out": 2, "power2.out": 3, "power3.out": 4, "power4.out": 5, "none": 1, "linear": 1 }[st.ease] || 2;
    var anims = L.property("ADBE Text Properties").property("ADBE Text Animators");

    // In: opacity 0 + blur + rise while selected; each word eases out of it over Fade from its start
    var a = anims.addProperty("ADBE Text Animator"); a.name = "In";
    var ap = a.property("ADBE Text Animator Properties");
    ap.addProperty("ADBE Text Opacity").setValue(0);
    var pos = ap.addProperty("ADBE Text Position 3D");
    pos.expression = 'var r=thisLayer.effect("Rise")(1); value.length>2?[0,r,0]:[0,r]';
    var bl = ap.addProperty("ADBE Text Blur");
    bl.expression = 'var b=thisLayer.effect("Blur")(1); [b,b]';
    var sel = a.property("ADBE Text Selectors").addProperty("ADBE Text Expressible Selector");
    sel.property("ADBE Text Range Type2").setValue(3);   // based on words
    // effect("x")(1) is the property object (always truthy in a condition): compare its .value
    sel.property("ADBE Text Expressible Amount").expression = WT +
      'var t0 = thisLayer.effect("One by one")(1).value == 1 ? wt(textIndex) : 0;\n' +
      'var d = Math.max(0.001, thisLayer.effect("Fade")(1));\n' +
      'var p = clamp((time - thisLayer.inPoint - t0) / d, 0, 1);\n' +
      '100 * Math.pow(1 - p, ' + POW + ');';

    // word gap: extra tracking on spaces only
    if (extraTrk !== 0) {
      var g = anims.addProperty("ADBE Text Animator"); g.name = "Word gap";
      g.property("ADBE Text Animator Properties").addProperty("ADBE Text Tracking Amount").setValue(extraTrk);
      var gs = g.property("ADBE Text Selectors").addProperty("ADBE Text Expressible Selector");
      gs.property("ADBE Text Range Type2").setValue(1);   // characters
      gs.property("ADBE Text Expressible Amount").expression = 'thisLayer.text.sourceText.value.toString().charAt(textIndex-1)==" " ? 100 : 0';
    }

    // highlight: the word being said takes the highlight color
    var h = anims.addProperty("ADBE Text Animator"); h.name = "Highlight";
    var hc = h.property("ADBE Text Animator Properties").addProperty("ADBE Text Fill Color");
    hc.expression = 'thisLayer.effect("Highlight color")(1)';
    var hs = h.property("ADBE Text Selectors").addProperty("ADBE Text Expressible Selector");
    hs.property("ADBE Text Range Type2").setValue(3);
    hs.property("ADBE Text Expressible Amount").expression = WT +
      'var on = thisLayer.effect("Highlight on")(1).value == 1;\n' +
      'var t = time - thisLayer.inPoint, a = wt(textIndex), b = 1e9;\n' +
      'if (textIndex < 4 && wt(textIndex + 1) > a) b = wt(textIndex + 1);\n' +
      '(on && t >= a && t < b) ? 100 : 0;';

    // expressions must evaluate: report any error (a broken selector silently selects everything)
    function errs(g) {
      for (var i = 1; i <= g.numProperties; i++) {
        var p = g.property(i);
        if (p.propertyType === PropertyType.PROPERTY) { if (p.canSetExpression && p.expression && p.expressionError) res.log.push(p.name + ": " + p.expressionError); }
        else errs(p);
      }
    }
    comp.time = 0.2; errs(L);

    // Essential Graphics
    comp.motionGraphicsTemplateName = CFG.name;
    var srcText = L.property("ADBE Text Properties").property("ADBE Text Document");
    function expose(p, n) { if (!p.addToMotionGraphicsTemplateAs(comp, n)) res.log.push("could not expose " + n); }
    expose(srcText, "Text");
    expose(L.property("ADBE Transform Group").property("ADBE Position"), "Position");
    // effect refs go stale once more effects/animators are added: look each one up again by name
    var names = ["Word 2 at", "Word 3 at", "Word 4 at", "One by one", "Fade", "Blur", "Rise", "Highlight on", "Highlight color"];
    for (var n = 0; n < names.length; n++) expose(L.property("ADBE Effect Parade").property(names[n]).property(1), names[n]);

    // preview frames: settled and mid-fade
    if (CFG.preview) {
      srcText.setValue(style(srcText.value, CFG.preview_text || "reason for"));
      for (var q = 0; q < CFG.preview.length; q++) {
        try { comp.saveFrameToPng(CFG.preview[q][0], new File(CFG.preview[q][1])); } catch (e) { res.log.push("png " + e); }
      }
      srcText.setValue(style(srcText.value, "caption"));
    }
    // the export takes a folder and names the file after the template: export to a temp folder, copy to CFG.out
    // AE only exports a template from a saved project. An untitled project is saved next to the .mogrt (it holds only
    // this comp); a project that already has a file is never saved by this script: then it stops and says so.
    // Dialogs are suppressed and the save comes right before the export (an open undo group or any change after the
    // save makes AE ask again).
    try { app.endUndoGroup(); } catch (e) {}
    app.beginSuppressDialogs();
    if (!app.project.file) app.project.save(new File(CFG.out.replace(/\.mogrt$/, ".aep")));
    else if (CFG.save_project) app.project.save();
    else if (app.project.dirty) throw new Error("the open AE project has unsaved changes; AE wants it saved before exporting a template");
    var old = new File(CFG.out); if (old.exists) old.remove();
    var tmp = new Folder(Folder.temp.fsName + "/tq_mogrt"); tmp.create();
    var prev = tmp.getFiles("*.mogrt"); for (var pv = 0; pv < prev.length; pv++) prev[pv].remove();
    var okx = comp.exportAsMotionGraphicsTemplate(true, tmp.fsName);
    app.endSuppressDialogs(false);
    var made = tmp.getFiles("*.mogrt")[0];
    res.ok = !!okx && !!made && made.copy(CFG.out); if (made) made.remove(); res.out = CFG.out;
    try { comp.openInViewer(); } catch (e) {}   // AE may rebuild the comp during the export
    res.size = size; res.baseline = base; res.x = x;
    try { if (!CFG.keep) comp.remove(); } catch (e) {}
  } catch (e) { res.error = String(e) + " line " + e.line; }
  out();
  try { app.endUndoGroup(); } catch (e) {}
  return res;
})();
