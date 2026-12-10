# Settings tab of the review panel: the tuning values an editor keeps asking for, as sliders, and the jobs that apply
# them. Values live in the show profile (show.json: cut.*, premiere.audio_fade.*, premiere.levels.*) and, for the
# per-episode look (key colour, crop), in the episode config ("look"). Used by tq/review.py:
#   GET /settings -> schema + values      POST /settings -> save
#   POST /run {job, ...} -> start a job   GET /job -> its state (steps with seconds, log)
# Jobs: rebuild (cut list -> plan -> fades), look (key/crop on the source clips, live), place (clone the episode
# sequence and lay the plan on the clone), fades and levels (these two edit the project FILE: Premiere saves, closes
# the project, the file is patched with the original kept beside it, and the project reopens).
import json, os, subprocess, sys, threading, time, datetime, gzip, re
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
import tqconfig

# (section path in show.json, key, label, min, max, step, unit, engine default, help)
SHOW = [
 ("Pacing", [
  (("cut",), "merge_gap", "Leave pauses shorter than", 0.3, 1.5, 0.05, "s", 0.6, "Pauses under this are never trimmed."),
  (("cut",), "tail", "Keep after the last word", 0.05, 0.5, 0.01, "s", 0.20, "Air left after a word when the pause behind it is cut."),
  (("cut",), "head", "Keep before the next word", 0.05, 0.4, 0.01, "s", 0.14, "Air left before a word when the pause in front of it is cut."),
  (("cut",), "min_pause_cut", "Smallest pause trim", 0.0, 0.6, 0.01, "s", 0.30, "A pause trim shorter than this is not made."),
  (("cut",), "min_cut", "Smallest filler / repeat cut", 0.0, 0.5, 0.01, "s", 0.20, "A filler or repeat cut shorter than this is not made."),
 ]),
 ("Layout", [
  (("cut",), "solo_min_s", "Solo after one speaker holds the floor for", 20, 300, 5, "s", 110.0, "Kept seconds one speaker must talk before the split becomes a solo."),
  (("cut",), "solo_enter_s", "Solo starts this long into the stretch", 0, 10, 0.5, "s", 4.0, ""),
  (("cut",), "solo_absorb_s", "Ignore interjections shorter than", 0, 10, 0.5, "s", 2.5, "The other speaker's short lines do not end a solo."),
 ]),
 ("Dialogue fades", [
  (("premiere", "audio_fade"), "frames", "Fade length", 1, 12, 1, "frames", 2, "Audio transition on every dialogue edit."),
  (("premiere", "audio_fade"), "shape", "Custom Fade curve", -100, 100, 1, "", -30, "The curve slider of Custom Fade (0 = straight)."),
 ]),
 ("Levels", [
  (("premiere", "levels"), "peak_db", "Normalize max peak to", -12, 0, 0.5, "dB", -1.0, "Each speaker's track gets its own gain so that speaker's loudest peak lands here."),
 ]),
]
# per speaker, per episode: Ultra Key + Crop on the source subclip (param index in the effect)
LOOK = [
 ("key", "Key colour", None, None, None, "", "Colour the Ultra Key removes. Sample it from this episode's screen."),
 ("transparency", "Transparency", 0, 100, 1, "", "Ultra Key > Matte Generation."),
 ("pedestal", "Pedestal", 0, 100, 1, "", "Raises the floor of the matte: clears grey residue on the screen."),
 ("shadow", "Shadow", 0, 100, 1, "", ""),
 ("choke", "Choke", 0, 100, 1, "", "Matte Cleanup."),
 ("crop_left", "Crop left", 0, 25, 0.1, "%", "Source crop (hides the edge of the screen / room)."),
 ("crop_right", "Crop right", 0, 25, 0.1, "%", ""),
]
UK = {"key": 2, "transparency": 4, "shadow": 6, "pedestal": 8, "choke": 11}; CROP = {"crop_left": 0, "crop_right": 2}


def _get(d, path, key, default):
    for p in path: d = d.get(p) or {}
    return d.get(key, default)


def show_path(cfg): return os.path.join(cfg["_show_dir"], "show.json")


def read(cfg):
    show = json.load(open(show_path(cfg), encoding="utf-8"))
    groups = [{"title": t, "items": [{"id": ".".join(p) + "." + k, "label": lab, "min": lo, "max": hi, "step": st, "unit": u, "default": dflt,
                                       "value": _get(show, p, k, dflt), "help": h} for p, k, lab, lo, hi, st, u, dflt, h in items]}
              for t, items in SHOW]
    look = cfg.get("look") or {}
    speakers = [{"id": s, "name": tqconfig.speaker(cfg, s).get("name", s), "clip": (cfg.get("premiere") or {}).get(s + "_video"),
                 "values": look.get(s, {})} for s in tqconfig.speakers(cfg)]
    seq = (cfg.get("premiere") or {}).get("sequence", cfg["episode"])
    return {"groups": groups, "look_fields": [{"id": i, "label": lab, "min": lo, "max": hi, "step": st, "unit": u, "help": h} for i, lab, lo, hi, st, u, h in LOOK],
            "speakers": speakers, "sequence": seq, "target": final_sequence(cfg), "job": JOB.state()}


def write(cfg, body):
    """body: {values: {"cut.tail": 0.2, ...}, look: {spk: {...}}, target: "sequence name"}"""
    changed = []
    sp = show_path(cfg); show = json.load(open(sp, encoding="utf-8"))
    known = {".".join(p) + "." + k: (p, k, lo, hi) for _, items in SHOW for p, k, _, lo, hi, *_ in items}
    for i, v in (body.get("values") or {}).items():
        if i not in known: continue
        p, k, lo, hi = known[i]; v = min(hi, max(lo, float(v))); v = int(v) if float(v).is_integer() and k in ("frames", "shape") else round(v, 3)
        d = show
        for q in p: d = d.setdefault(q, {})
        if d.get(k) != v: d[k] = v; changed.append(i)
    if changed:
        json.dump(show, open(sp, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False); open(sp, "a", encoding="utf-8", newline="\n").write("\n")
        cfg["_show"] = show
    ep_changed = False
    if "look" in body and body["look"] != (cfg.get("look") or {}): cfg["look"] = body["look"]; ep_changed = True; changed.append("look")
    if body.get("target") and body["target"] != cfg.get("review_sequence"): cfg["review_sequence"] = body["target"]; ep_changed = True; changed.append("target")
    if ep_changed: tqconfig.save(cfg)
    return {"ok": True, "changed": changed}


# ---------------------------------------------------------------- jobs
class Job:
    def __init__(self): self.lock = threading.Lock(); self.s = {"running": False, "name": None, "steps": [], "log": [], "error": None, "total_s": None}
    def state(self):
        with self.lock: return json.loads(json.dumps(self.s))
    def start(self, name, fn):
        with self.lock:
            if self.s["running"]: return {"ok": False, "error": f"'{self.s['name']}' is still running"}
            self.s = {"running": True, "name": name, "steps": [], "log": [], "error": None, "total_s": None,
                      "started": datetime.datetime.now().isoformat(timespec="seconds")}
        def run():
            t0 = time.time()
            try: fn()
            except BaseException as e: self.set(error=str(e)[-1500:]); self.log("FAILED: " + str(e)[-600:])
            self.set(running=False, total_s=round(time.time() - t0, 1))
        threading.Thread(target=run, daemon=True).start(); return {"ok": True}
    def set(self, **kw):
        with self.lock: self.s.update(kw)
    def log(self, msg):
        with self.lock: self.s["log"].append(msg); self.s["log"] = self.s["log"][-60:]
    def step(self, title, fn):
        with self.lock: self.s["steps"].append({"title": title, "s": None}); i = len(self.s["steps"]) - 1
        t = time.time(); r = fn()
        with self.lock: self.s["steps"][i]["s"] = round(time.time() - t, 1)
        return r
JOB = Job()


def py(script, *args, gpu=False):
    p = subprocess.run([tqconfig.gpu_python() if gpu else sys.executable, os.path.join(HERE, script), *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode: raise RuntimeError(f"{script}: " + (p.stdout + p.stderr)[-800:])
    return p.stdout


def node(mode, target, arg=None):
    """premiere-mcp/server/test/call.mjs: tool <name> <args dict> | uxp <js text> | jsx <jsx text>. Returns its result."""
    import tempfile
    srv = tqconfig.premiere_mcp("server"); tmp = os.path.join(tempfile.gettempdir(), "tq_panel")
    os.makedirs(tmp, exist_ok=True); f = os.path.join(tmp, "arg." + ("json" if mode == "tool" else "js" if mode == "uxp" else "jsx"))
    open(f, "w", encoding="utf-8", newline="\n").write(json.dumps(arg) if mode == "tool" else target)
    cmd = ["node", "test/call.mjs", "tool", target, "@" + f] if mode == "tool" else ["node", "test/call.mjs", mode, f, "900"]
    p = subprocess.run(cmd, cwd=srv, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout[p.stdout.find("{"):]
    try: r = json.loads(out)["result"]
    except Exception: raise RuntimeError(f"premiere call failed: {(p.stdout + p.stderr)[-600:]}")
    if isinstance(r, str):
        try: r = json.loads(r)
        except Exception: pass
    if isinstance(r, dict) and (r.get("error") or r.get("ok") is False): raise RuntimeError(f"Premiere: {json.dumps(r)[:600]}")
    return r.get("result", r) if isinstance(r, dict) and set(r) <= {"ok", "result"} else r


def edl_stats(W):
    e = json.load(open(os.path.join(W, "edl.json"))); seg = e["segments"]
    g = [(seg[i + 1][0] - seg[i][1]) / 30 for i in range(len(seg) - 1)]
    return {"joins": len(g), "output_min": round(sum(b - a for a, b in seg) / 30 / 60, 2), "cuts_under_0.3s": sum(1 for x in g if x < 0.3 - 1e-6),
            "solo_runs": len((e.get("stats") or {}).get("solo", []))}


def job_rebuild(cfg):
    ep = cfg["_path"]; W = cfg["work"]; before = edl_stats(W)
    for s in ("build_edl", "make_plan"): JOB.step(s, lambda s=s: py(s + ".py", ep))
    after = edl_stats(W); JOB.log(f"before {before}"); JOB.log(f"after  {after}")
    JOB.log("The timeline is unchanged. 'Place on a new copy' lays this cut list on a fresh copy of the sequence.")


JSX_FIND = 'var p=app.project,seq=null;for(var i=0;i<p.sequences.numSequences;i++)if(p.sequences[i].name===%s)seq=p.sequences[i];if(!seq)throw new Error("no sequence "+%s);'


def job_look(cfg):
    look = cfg.get("look") or {}; pr = cfg.get("premiere") or {}
    jobs = [{"clip": pr.get(s + "_video"), "v": look.get(s) or {}} for s in tqconfig.speakers(cfg) if look.get(s) and pr.get(s + "_video")]
    if not jobs: raise RuntimeError("no look values saved for this episode")
    js = "const JOBS = " + json.dumps(jobs) + "; const UK = " + json.dumps(UK) + "; const CROP = " + json.dumps(CROP) + r""";
const p = await getProject(); const out = [];
for (const j of JOBS) {
  const it = await findItem(p, j.clip); const ch = await ppro.ClipProjectItem.cast(it.item || it).getComponentChain(ppro.Constants.MediaType.VIDEO);
  let uk = null, cr = null;
  for (let i = 0; i < ch.getComponentCount(); i++) { const m = await ch.getComponentAtIndex(i).getMatchName(); if (m === "AE.ADBE Ultra Key") uk = ch.getComponentAtIndex(i); if (m === "AE.ADBE AECrop") cr = ch.getComponentAtIndex(i); }
  const acts = []; const miss = [];
  for (const k in j.v) {
    const v = j.v[k]; let prm = null, val = v;
    if (k in UK) { if (!uk) { miss.push("Ultra Key"); continue; } prm = uk.getParam(UK[k]); if (k === "key") { const h = String(v).replace("#", ""); val = new ppro.Color(parseInt(h.slice(0, 2), 16) / 255, parseInt(h.slice(2, 4), 16) / 255, parseInt(h.slice(4, 6), 16) / 255, 1); } }
    else if (k in CROP) { if (!cr) { miss.push("Crop"); continue; } prm = cr.getParam(CROP[k]); }
    else continue;
    acts.push([prm, val]);
  }
  let ok = !acts.length;
  if (acts.length) p.lockedAccess(() => { ok = p.executeTransaction((ca) => { for (const [prm, val] of acts) ca.addAction(prm.createSetValueAction(prm.createKeyframe(val), true)); }, "Settings: look " + j.clip); });
  out.push({ clip: j.clip, set: acts.length, ok, missing: [...new Set(miss)] });
}
return out;"""
    r = JOB.step("key + crop on the source clips", lambda: node("uxp", js)); JOB.log(json.dumps(r))


def job_place(cfg, target=None):
    seq = (cfg.get("premiere") or {}).get("sequence", cfg["episode"]); W = cfg["work"]
    name = target or f"{cfg['episode']} auto {datetime.datetime.now():%H%M}"; plan = os.path.join(W, "plan.json").replace("\\", "/")
    q = json.dumps(seq); n = json.dumps(name)
    def clone():
        return node("jsx", "tqRun(function(){" + JSX_FIND % (q, q) + "for(var k=0;k<p.sequences.numSequences;k++)if(p.sequences[k].name===" + n + ")throw new Error(" + n + "+' already exists');"
                    "p.save();var ids={};for(var a=0;a<p.sequences.numSequences;a++)ids[p.sequences[a].sequenceID]=1;seq.clone();var c=null;"
                    "for(var b=0;b<p.sequences.numSequences;b++)if(!ids[p.sequences[b].sequenceID])c=p.sequences[b];if(!c)throw new Error('clone not found');c.name=" + n + ";"
                    "for(var d=0;d<p.sequences.numSequences;d++){var s2=p.sequences[d];if(s2.sequenceID!==c.sequenceID){try{s2.close();}catch(e){}}}return c.name;})")
    JOB.step(f"clone '{seq}' -> '{name}', close other timelines", clone)
    args = {"sequence": name, "plan_file": plan}
    # other timelines open as tabs make Premiere's script objects go stale mid-edit (the tools park on another sequence
    # after each call, which opens it): close everything but the copy before every step
    alone = "tqRun(function(){var p=app.project,n=0;for(var i=0;i<p.sequences.numSequences;i++){var s=p.sequences[i];if(s.name!==" + n + "){try{if(s.close())n++;}catch(e){}}}return n;})"
    def tool_step(tool, a=args):
        node("jsx", alone); return node("tool", tool, a)
    for tool in ("ppro_place_from_plan", "ppro_set_layout", "ppro_add_video_transitions", "ppro_set_markers_from_json", "ppro_place_intro_outro"):
        r = JOB.step(tool, lambda tool=tool: tool_step(tool))
        if tool == "ppro_place_from_plan" and not r.get("ok"): raise RuntimeError("placement does not match the plan: " + json.dumps(r.get("mismatches"))[:400])
    fr = int(tqconfig.setting(cfg, "premiere", "audio_fade", {}).get("frames", 2))
    JOB.step("audio transitions on every edit", lambda: tool_step("ppro_audio_transitions", dict(args, all_edits=True, frames=2)))
    JOB.step("per-cut fades from the review", lambda: tool_step("ppro_audio_transitions"))
    node("jsx", "tqRun(function(){app.project.save();return 1;})")
    JOB.log(f"placed on '{name}'. Fades are 2-frame Constant Power until 'Apply fades' runs ({fr} frames, Custom Fade).")


def _closed_patch(title, sequence, make):
    """save + close the project, make(path, out) writes the patched file, swap it in (original kept), reopen."""
    q = json.dumps(sequence)
    path = JOB.step("save and close the project", lambda: node("jsx", "tqRun(function(){" + JSX_FIND % (q, q) + "var f=p.path;p.save();p.closeDocument(1,0);return f;})"))
    path = str(path).replace("\\\\?\\", "")
    try:
        out = path[:-7] + ".patched.prproj"
        JOB.step(title, lambda: make(path, out))
        import xml.parsers.expat
        def check():
            o, n = gzip.open(path, "rb").read(), gzip.open(out, "rb").read()
            xml.parsers.expat.ParserCreate().Parse(n, True)
            if o.count(b"ObjectID=") != n.count(b"ObjectID="): raise RuntimeError("object count changed: not using the patched file")
        JOB.step("validate the patched file", check)
        keep = path[:-7] + f".before-{datetime.datetime.now():%m%d-%H%M%S}.prproj"
        os.replace(path, keep); os.replace(out, path); JOB.log("original kept as " + os.path.basename(keep))
    finally:
        pj = json.dumps(path)
        JOB.step("reopen the project", lambda: node("jsx", "tqRun(function(){app.openDocument(" + pj + ",true,true,true);" + JSX_FIND % (q, q) + "p.openSequence(seq.sequenceID);return p.name;})"))


def job_fades(cfg, target):
    f = tqconfig.setting(cfg, "premiere", "audio_fade", {}) or {}; frames = int(f.get("frames", 2)); shape = int(f.get("shape", -30))
    def make(path, out): JOB.log(py("custom_fades.py", path, target, "--shape", str(shape), "--frames", str(frames), "--tracks", "A1", "A2", "--out", out).strip().splitlines()[0])
    _closed_patch(f"Custom Fade, {frames} frames, curve {shape}", target, make)


def measure_peak(cfg, target):
    """loudest sample over the dialogue clips of the target sequence (each speaker's raw file, clip in/out)"""
    import numpy as np
    W = cfg["work"]; dump = os.path.join(W, "_levels_timeline.json")
    node("tool", "ppro_read_timeline", {"sequence": target, "audio_tracks": [1, 2], "video_tracks": [], "markers": False, "out_file": dump.replace("\\", "/")})
    t = json.load(open(dump)); peaks = {}
    for k, spk in zip(t["audio"], tqconfig.speakers(cfg)):
        raw = subprocess.run([tqconfig.ffmpeg(), "-v", "error", "-i", cfg["raw"][spk], "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True).stdout
        x = np.abs(np.frombuffer(raw, np.float32).reshape(-1, 2)).max(1)
        peaks[spk] = float(max((x[int(c["in"] / 30 * 48000):int(c["out"] / 30 * 48000)].max(initial=0.0) for c in k["clips"]), default=0.0))
    return peaks


def job_levels(cfg, target):
    import math
    want = float((tqconfig.setting(cfg, "premiere", "levels", {}) or {}).get("peak_db", -1.0))
    peaks = JOB.step("measure peaks over the dialogue clips", lambda: measure_peak(cfg, target))
    # one gain per speaker track (Normalize Max Peak with one track selected at a time): a quieter mic is brought up too
    gains = {"A%d" % (n + 1): 10 ** (want / 20) / v for n, v in enumerate(peaks.values()) if v > 0}
    note = ", ".join(f"{s} peak {20 * math.log10(v):.2f} -> {t} {20 * math.log10(gains[t]):+.2f} dB" for (s, v), t in zip(peaks.items(), gains))
    JOB.log(note)
    def make(path, out): JOB.log(py("clip_gain.py", path, target, "--gain", *[f"{t}={g!r}" for t, g in gains.items()], "--out", out).strip().splitlines()[0][:300])
    _closed_patch("clip gain " + ", ".join(f"{t} {20 * math.log10(g):+.2f} dB" for t, g in gains.items()), target, make)


def final_sequence(cfg):
    """The episode's own final sequence: the one the Settings tab targets (episode config "review_sequence"), else
    "<sequence> auto (review)". Never whatever sequence happens to be open in Premiere."""
    seq = (cfg.get("premiere") or {}).get("sequence", cfg["episode"])
    return cfg.get("review_sequence") or seq + " auto (review)"


def youtube(cfg, target=None, read=True):
    """YouTube / Spotify chapter list from the chapter markers (plain markers without a length; not SHORT / COLD OPEN)
    of the EPISODE's own final sequence (final_sequence), read from Premiere by its name, never whichever sequence is
    open. The last good read is kept in <work>/timeline_final.json and used while Premiere can't be read; with neither,
    the markers make_plan placed (plan.json, without the editor's own changes). Returns the text (one line per
    chapter, for YouTube) and the same as HTML paragraphs (for Spotify's editor, which drops single line breaks and
    doubles blank lines). Also written to <work>/youtube_chapters.txt."""
    import time
    target = target or final_sequence(cfg); err = None; tl = None
    cache = os.path.join(cfg["work"], "timeline_final.json"); src = "premiere"
    skip = lambda n: n.upper().startswith(("SHORT", "COLD OPEN"))
    try:
        if not read and os.path.exists(cache): raise RuntimeError("")
        if JOB.state().get("running"): raise RuntimeError("a job is running")
        tl = node("tool", "ppro_read_timeline", {"sequence": target, "video_tracks": [1], "audio_tracks": [1], "markers": True})
        if not isinstance(tl, dict) or "markers" not in tl: raise RuntimeError("unexpected answer from Premiere")
        if tl.get("sequence") and tl["sequence"] != target: raise RuntimeError(f'Premiere answered for "{tl["sequence"]}", not "{target}"')
        tl["_read_at"] = time.strftime("%Y-%m-%d %H:%M")
        tmp = cache + ".tmp"; json.dump(tl, open(tmp, "w", encoding="utf-8", newline="\n")); os.replace(tmp, cache)
    except Exception as e:
        err = (None if not str(e) else "Premiere panel not connected" if "not connected" in str(e)
               else f'"{target}" is not in the project open in Premiere' if "Sequence not found" in str(e) else str(e)[:300]); tl = None
        if os.path.exists(cache):
            try:
                c = json.load(open(cache, encoding="utf-8"))
                if c.get("sequence") in (None, target) and "markers" in c: tl, src = c, "saved"
            except Exception: pass
    if tl is not None:
        fps = tl.get("fps") or 30
        ms = [(m["s"] / fps, m["name"]) for m in tl["markers"] if not m.get("dur") and not skip(m["name"])]
    else:
        src = "plan"
        try:
            plan = json.load(open(os.path.join(cfg["work"], "plan.json"), encoding="utf-8"))
            ms = [(float(m["start"]), m["name"]) for m in plan["markers"] if not m.get("dur") and not skip(m["name"])]
        except Exception: ms = []
    ms.sort(); long = bool(ms) and ms[-1][0] >= 3600
    def tc(x):
        x = int(x); return "%d:%02d:%02d" % (x // 3600, x % 3600 // 60, x % 60) if long else "%02d:%02d" % (x // 60, x % 60)
    intro = (tqconfig.setting(cfg, "premiere", "youtube_intro", None) or "Intro")
    lines = ([] if ms and int(ms[0][0]) == 0 else [(0, intro)]) + ms
    # YouTube's own rules for chapters in a description: first at 00:00, at least 3, each at least 10 s long
    warn = [] if len(lines) >= 3 else ["YouTube needs at least 3 chapters"]
    for (a, x), (b, y) in zip(lines, lines[1:]):
        if b - a < 10: warn.append(f'"{x}" is only {b - a:.0f} s long (YouTube needs 10 s)')
    text = "\n".join(tc(t) + " " + n for t, n in lines)
    esc = lambda x: x.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = "".join("<p>" + esc(tc(t) + " " + n) + "</p>" for t, n in lines)
    if src != "plan" or not os.path.exists(os.path.join(cfg["work"], "youtube_chapters.txt")):
        try: open(os.path.join(cfg["work"], "youtube_chapters.txt"), "w", encoding="utf-8").write(text + "\n")
        except Exception: pass
    return {"text": text, "html": html, "count": len(lines), "warnings": warn, "source": src, "sequence": target,
            "read_at": (tl or {}).get("_read_at"), "error": err, "at": time.strftime("%H:%M:%S")}


def yt_parts(cfg):
    """The text parts of the YouTube / Spotify description around the chapters. Show-wide parts (every episode) live in
    show.json "youtube": about (the show paragraph), links, heading (the line over the chapters). Per episode, in the
    episode config "youtube": description, links (extra links for this episode, e.g. an article referenced).
    Tags (YouTube's tag field, comma-separated, not part of the description): show-wide in show.json "youtube" tags,
    this episode's in the episode config "youtube" tags."""
    show = (cfg.get("_show") or {}).get("youtube") or {}; ep = cfg.get("youtube") or {}
    return {"description": ep.get("description", ""), "ep_links": ep.get("links", ""), "ep_tags": ep.get("tags", ""),
            "about": show.get("about", ""), "show_links": show.get("links", ""), "heading": show.get("heading", "Timestamps:"),
            "show_tags": show.get("tags", "")}


def yt_parts_write(cfg, body):
    changed = []; cur = yt_parts(cfg)
    ep = dict(cfg.get("youtube") or {})
    for k, key in (("description", "description"), ("ep_links", "links"), ("ep_tags", "tags")):
        if k in body and body[k] != cur[k]: ep[key] = body[k]; changed.append(k)
    if changed: cfg["youtube"] = ep; tqconfig.save(cfg)
    sh = {k: body[k] for k in ("about", "show_links", "heading", "show_tags") if k in body and body[k] != cur[k]}
    if sh:
        sp = show_path(cfg); show = json.load(open(sp, encoding="utf-8")); y = show.setdefault("youtube", {})
        for k, v in sh.items(): y[{"show_links": "links", "show_tags": "tags"}.get(k, k)] = v
        json.dump(show, open(sp, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False); open(sp, "a", encoding="utf-8", newline="\n").write("\n")
        cfg["_show"] = show; changed += list(sh)
    return {"ok": True, "changed": changed, **yt_parts(cfg)}


def job_repace(cfg):
    """A pacing value changed during the review: the cut list again WITHOUT the review applied (the panel's rows are
    built on that; build_edl applies review.json once the review is done), so the Listen tab plays the new pacing."""
    ep = cfg["_path"]; W = cfg["work"]; before = edl_stats(W)
    JOB.step("build_edl --no-review", lambda: py("build_edl.py", ep, "--no-review"))
    for s in ("make_plan", "fades"): JOB.step(s, lambda s=s: py(s + ".py", ep))
    JOB.log(f"before {before}"); JOB.log(f"after  {edl_stats(W)}")


def run(cfg, body, after_rebuild=None):
    job = body.get("job"); target = body.get("target") or cfg.get("review_sequence")
    def rebuild(fn=job_rebuild):
        fn(cfg)
        if after_rebuild: JOB.step("reload the panel's data", after_rebuild)
    fns = {"rebuild": rebuild, "repace": lambda: rebuild(job_repace), "look": lambda: job_look(cfg), "place": lambda: job_place(cfg, body.get("new_name")),
           "fades": lambda: job_fades(cfg, target), "levels": lambda: job_levels(cfg, target)}
    if job not in fns: return {"ok": False, "error": "unknown job"}
    if job in ("fades", "levels") and not target: return {"ok": False, "error": "no target sequence"}
    return JOB.start(job, fns[job])
