# Invariants every edl.json / plan.json / fades.json must satisfy, written down from what the code and the Premiere
# tools silently rely on. check(work, cfg, show) -> list of violations (strings); empty = all hold.
#   python tests/invariants.py <work dir> <episode.json> <show.json>      (or use tests/test_invariants.py)
# Each invariant has an id (I1..) so a counterexample can be named in a bug report or a test.
import json, os, sys
from collections import defaultdict


FILLERS = {"um", "uh", "umm", "uhm", "uhh", "er", "erm", "ah", "hmm", "hm", "mm", "eh"}


def _disjoint_sorted(iv): return all(a < b for a, b in iv) and all(x[1] <= y[0] for x, y in zip(iv, iv[1:]))


def _union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out


def check(work, cfg, show, words=None):
    E = json.load(open(os.path.join(work, "edl.json"))); P = json.load(open(os.path.join(work, "plan.json")))
    S = [s["id"] for s in show["speakers"]]; FPS = show.get("fps", 30); TRK = show["premiere"]["tracks"]
    OFF = cfg["sync"]["offsets_frames"]; bad = []
    def v(i, msg):
        if len(bad) < 60: bad.append(f"{i}: {msg}")
    seg = E["segments"]
    # ---------------- edl ----------------
    if not all(isinstance(x, int) for ab in seg for x in ab): v("I1", "segment bounds are not whole frames")
    if not _disjoint_sorted(seg): v("I1", "segments not sorted / overlapping / empty")
    lo, hi = cfg["show"]["start"] * FPS, cfg["show"]["end"] * FPS
    if seg and (seg[0][0] < lo - 1 or seg[-1][1] > hi + 1): v("I2", f"segments leave the show range {seg[0][0]}..{seg[-1][1]} vs {lo:.0f}..{hi:.0f}")
    vid = [[a, b] for a, b, _ in E["video"]]
    if _union(vid) != _union(seg): v("I3", "video pieces do not cover exactly the kept segments")
    if not _disjoint_sorted(vid): v("I3", "video pieces overlap / unsorted")
    for a, b, lay in E["video"]:
        if lay not in S + ["both"]: v("I3", f"unknown layout {lay!r}")
    for s in S:
        au = E["audio"][s]
        if not _disjoint_sorted(au): v("I4", f"{s} audio clips overlap / unsorted / empty")
        k = 0
        for a, b in au:                       # every audio clip lies inside ONE kept segment (sound never without picture)
            while k < len(seg) and seg[k][1] <= a: k += 1
            if k >= len(seg) or a < seg[k][0] or b > seg[k][1]: v("I4", f"{s} audio {a}-{b} is not inside a kept segment")
    # ---------------- plan ----------------
    C, SHOW0, SE = P["C"], P["SHOW0"], P["SE"]
    if SE - SHOW0 != sum(b - a for a, b in seg): v("I5", f"show length on the timeline {SE - SHOW0} != kept frames {sum(b - a for a, b in seg)}")
    by = defaultdict(list)
    for c in P["clips"]: by[c["t"]].append(c)
    for t, cl in by.items():
        cl.sort(key=lambda c: c["s"])
        for c in cl:
            if c["d"] <= 0: v("I6", f"{t} clip at {c['s']} has length {c['d']}")
            if c["s"] < 0 or c["s"] + c["d"] > SE: v("I6", f"{t} clip {c['s']}+{c['d']} leaves the timeline 0..{SE}")
            if c["i"] < 0: v("I6", f"{t} clip at {c['s']} has a negative source in-point {c['i']}")
        for x, y in zip(cl, cl[1:]):
            if x["s"] + x["d"] > y["s"]: v("I7", f"{t} clips overlap on the timeline at {y['s']} (a later overwrite would eat the earlier clip)")
    sp_tracks = [TRK["solo"][s] for s in S] + [TRK["split"][s] for s in S]
    cover = [[0, C], [SHOW0, SE]] if C else [[SHOW0, SE]]
    for t in sp_tracks:                        # every speaker video track is filled wherever there is programme
        got = _union([[c["s"], c["s"] + c["d"]] for c in by[t]])
        if got != _union(cover): v("I8", f"{t} does not tile the programme: {got[:3]}... vs {cover}")
    # I9 sync: at every timeline frame all tracks show the same reference frame (picture and sound never drift)
    ref_at = {}
    def ref(c): return c["i"] - OFF.get(c["item"], 0) if c["item"][:-1] in S else None
    edges = sorted({c["s"] for t in sp_tracks for c in by[t]})
    for t in sp_tracks + [TRK["audio"][s] for s in S]:
        for c in by[t]:
            r = ref(c)
            if r is None: continue
            key = c["s"]
            # reference frame this clip shows at its own start; compare with the speaker-video clip covering that frame
            base = ref_at.setdefault(("v", key), None)
            host = next((x for x in by[sp_tracks[0]] if x["s"] <= key < x["s"] + x["d"]), None)
            if host is None: v("I9", f"{t} clip at {key} has no picture under it"); continue
            want = ref(host) + (key - host["s"])
            if r != want: v("I9", f"{t} clip at timeline {key}: reference frame {r}, picture there is {want} (off by {r - want} frames)")
    # I10 layout: at every clip start exactly one layout is on (all split tracks, or one solo track), matching backgrounds
    SBG = show["premiere"].get("solo_background", {})
    for f in edges:
        on = lambda t: next((not c.get("dis") for c in by[t] if c["s"] <= f < c["s"] + c["d"]), None)
        solo = [s for s in S if on(TRK["solo"][s])]; split = [s for s in S if on(TRK["split"][s])]
        ok = (not solo and len(split) == len(S)) or (len(solo) == 1 and not split)
        if not ok: v("I10", f"timeline {f}: solo on {solo}, split on {split}")
        for s in SBG:
            b_on = on(SBG[s]["track"])
            if b_on is not None and b_on != (solo == [s]): v("I10", f"timeline {f}: solo background of {s} is {'on' if b_on else 'off'} while solo={solo}")
    # I11 switches: exactly the frames where the layout changes without a gap; every layout track has an edit there
    lay_at = lambda f: tuple(s for s in S if next((not c.get("dis") for c in by[TRK["solo"][s]] if c["s"] <= f < c["s"] + c["d"]), False))
    for sw in P["switches"]:
        if lay_at(sw) == lay_at(sw - 1): v("I11", f"switch at {sw} but the layout does not change")
        for t in P["spec"]["layout_tracks"]:
            if not any(c["s"] + c["d"] == sw for c in by[t]): v("I11", f"switch at {sw}: no clip ends there on {t} (the transition has nothing to sit on)")
    for f in edges:
        if f > SHOW0 and f < SE and lay_at(f) != lay_at(f - 1) and f not in P["switches"]: v("I11", f"layout changes at {f} but it is not in switches")
    # I12 markers and nests
    for m in P["markers"]:
        if m["start"] < 0 or m["start"] * FPS > SE + 0.5 or m["dur"] < 0: v("I12", f"marker {m['name']!r} at {m['start']} dur {m['dur']} outside 0..{SE / FPS:.2f}")
        if abs(m["start"] * FPS - round(m["start"] * FPS)) > 1e-6: v("I12", f"marker {m['name']!r} is not on a frame")
    for k in ("intro_nest", "outro_nest"):
        n = P.get(k)
        if n and (n["s"] < 0 or n["d"] <= 0 or n["i"] < 0): v("I12", f"{k} {n}")
    if not (0 <= P["D"] <= P["U"] <= SE): v("I12", f"outro window D={P['D']} U={P['U']} SE={SE}")
    # I13 fades.json: both fades fit in their clip
    fp = os.path.join(work, "fades.json")
    if os.path.exists(fp):
        dur = {(c["t"], c["s"]): c["d"] / FPS for c in P["clips"]}
        for f in json.load(open(fp)):
            d = dur.get((f["t"], f["s"]))
            if d is None: v("I13", f"fade for a clip that is not in the plan: {f}")
            elif f["fi"] <= 0 or f["fo"] <= 0 or f["fi"] + f["fo"] > d + 1e-9: v("I13", f"fades {f['fi']}+{f['fo']} do not fit in a {d:.3f} s clip at {f['s']}")
    # I14 per-cut fades point at a real edit
    cuts_tl = {c["s"] for t in [TRK["audio"][s] for s in S] for c in by[t]} | {c["s"] + c["d"] for t in [TRK["audio"][s] for s in S] for c in by[t]}
    for f in P.get("audio_fades", []):
        if round(f["t"] * FPS) not in cuts_tl: v("I14", f"audio fade at {f['t']} s is not on a dialogue edit")
    # I15 no cut inside a word: a kept segment / audio edge never falls strictly inside a word that is otherwise kept
    if words:
        pinned = set()
        rp = os.path.join(work, "review.json")
        if os.path.exists(rp):
            R = json.load(open(rp))
            for d in R.get("decisions", {}).values():
                if d.get("a2") is not None: pinned |= {round(d["a2"] * FPS), round(d["b2"] * FPS)}
            for u in R.get("user_cuts", []): pinned |= {round(u["a"] * FPS), round(u["b"] * FPS)}
        sh = cfg.get("show") or {}             # the editor's show start / end are hand edges too, kept exactly
        pinned |= {round(sh[k] * FPS) for k in ("start", "end") if sh.get(k) is not None}
        n15 = 0
        for s in S:
            edges_s = sorted({x for a, b in E["audio"][s] for x in (a, b)})
            import bisect
            for w in words.get(s, []):
                a, b = w["s"] * FPS, w["e"] * FPS
                if b - a < 2.0: continue                      # a word shorter than 2 frames has no "inside"
                if w["fillers"] and not w["w"]: continue           # a filler is cut on purpose
                if w["n"] in FILLERS or not w["n"]: continue      # no letters ("-": the transcript's cut-off mark)
                k = bisect.bisect_right(edges_s, a + 1.0)     # an edge more than 1 frame inside the word on both sides
                if k < len(edges_s) and edges_s[k] < b - 1.0 and not any(abs(edges_s[k] - p) <= 1 for p in pinned):
                    n15 += 1
                    if n15 <= 8: v("I15", f"{s} audio edge at frame {edges_s[k]} ({edges_s[k] / FPS:.2f} s) is inside the word {w['raw']!r} {w['s']:.2f}-{w['e']:.2f}")
        if n15 > 8: v("I15", f"... {n15} edges inside words in total")
    # ---------------- past bugs, as invariants ----------------
    R = json.load(open(os.path.join(work, "review.json"))) if os.path.exists(os.path.join(work, "review.json")) else {}
    kept = [False] * (seg[-1][1] + 2 if seg else 2)
    for a, b in seg:
        for x in range(a, b): kept[x] = True
    # I16 a cut drawn or edge-edited by hand is exact: none of its frames survive (panel edits were once re-snapped)
    hand = [(u["a"], u["b"]) for u in R.get("user_cuts", []) if u.get("decision", "cut") == "cut" and u.get("kind", "cut") == "cut"]
    hand += [(d["a2"], d["b2"]) for d in R.get("decisions", {}).values() if d.get("a2") is not None and d.get("action") == "cut" and d.get("group") in ("edl", "det")]
    for a, b in hand:
        fa, fb = int(round(a * FPS)), int(round(b * FPS))
        left = [x for x in range(fa, fb) if x < len(kept) and kept[x]]
        if left: v("I16", f"hand cut {a:.3f}-{b:.3f} s: {len(left)} of its frames are still in the edit (first {left[0]})")
    # I17 a mute drawn by hand silences that speaker there (drawn mutes were once ignored by build_edl)
    for u in R.get("user_cuts", []):
        if u.get("decision") != "mute": continue
        fa, fb = u["a"] * FPS, u["b"] * FPS
        for a, b in E["audio"][u["spk"]]:
            if min(b, fb) - max(a, fa) > 1.0: v("I17", f"drawn mute {u['a']:.2f}-{u['b']:.2f} on {u['spk']} but audio clip {a}-{b} plays through it")
    # I18 no sliver: every stretch removed inside the show is at least 2 frames long (a 1-frame hole is a click, not a cut)
    for (a, b), (c, d) in zip(seg, seg[1:]):
        if c - b < 2 and not any(abs(b - round(x * FPS)) <= 1 or abs(c - round(y * FPS)) <= 1 for x, y in hand): v("I18", f"{c - b}-frame hole between segments at {b}")
    for a, b in seg:
        if b - a < 2: v("I18", f"kept segment {a}-{b} is {b - a} frame long")
    # I21 loose intro / outro: every recipe clip is in the plan at anchor + offset + at (intro: cold-open end, outro: show
    # end), keeps its source range, never starts before frame 0, and a part with a recipe has no nest
    PRm = show["premiere"]; got = P.get("loose") or []
    for part, anchor, nk in (("intro", P["C"], "intro_nest"), ("outro", P["SE"], "outro_nest")):
        L = (PRm.get(part) or {}).get("loose")
        mine = [c for c in got if c.get("part") == part]
        if not L:
            if mine: v("I21", f"{part}: {len(mine)} loose clips without a recipe")
            continue
        if P.get(nk) or any(n["key"] == nk for n in P["spec"].get("nests", [])): v("I21", f"{part}: recipe and nest both placed")
        if len(mine) != len(L["clips"]): v("I21", f"{part}: {len(mine)} of {len(L['clips'])} recipe clips in the plan")
        for r, c in zip(L["clips"], mine):
            if c["s"] != anchor + L.get("offset", 0) + r["at"] or c["s"] < 0: v("I21", f"{part} {r['item']}: at {c['s']}, anchor {anchor}")
            if (c["in"], c["out"], c["d"]) != (r["in"], r["out"], r["out"] - r["in"]): v("I21", f"{part} {r['item']}: source range changed")
            rb = P["spec"]["remove_before_nests"]
            if r["item"] not in rb["names"] or r["track"] not in rb["tracks"]: v("I21", f"{part} {r['item']}: a rerun would not remove it first")
    # I19 / I20 detector candidates: inside kept picture; a 'nonspeech' cut never covers a transcribed word (smeared words were once cut as noise)
    dp = os.path.join(work, "detections.json")
    if os.path.exists(dp):
        D = json.load(open(dp))
        for c in D["cuts"]:
            fa, fb = int(round(c[0] * FPS)), int(round(c[1] * FPS))
            out = sum(1 for x in range(fa, fb) if x >= len(kept) or not kept[x])
            if c[3] == "leftover":   # spans ONE removed join by design: both edges in kept picture, one hole between
                ins = [x < len(kept) and kept[x] for x in range(fa, fb)]
                holes = sum(1 for k in range(1, len(ins)) if ins[k - 1] and not ins[k])
                if not ins or not ins[0] or not ins[-1] or holes > 1: v("I19", f"candidate leftover {c[0]:.2f}-{c[1]:.2f} spans more than one join or ends outside the kept picture")
            elif out > 2: v("I19", f"candidate {c[3]} {c[0]:.2f}-{c[1]:.2f}: {out} of {fb - fa} frames are outside the kept picture")
            if c[3] == "nonspeech" and words:
                for s in S:
                    for w in words[s]:
                        if w["e"] <= c[0] or w["s"] >= c[1]: continue
                        if min(w["e"], c[1]) - max(w["s"], c[0]) > 0.5 * (w["e"] - w["s"]) and not (w["fillers"] and not w["w"]):
                            v("I20", f"'nonspeech' candidate {c[0]:.2f}-{c[1]:.2f} covers the word {w['raw']!r} {w['s']:.2f}-{w['e']:.2f} ({s})")
    return bad


def loud_edges(work, cfg_path, margin_db=6.0):
    """Edits that sit on loud audio (the cut is heard): [(frame, speaker, 'picture'|'mic')], hand-set edges excluded.
    Judged by the mic level around the edge (+-20 ms over the threshold + margin), not by word labels."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tq"))
    import numpy as np, tqconfig
    from vadlib import load_db, shift
    cfg = tqconfig.load(cfg_path); S = tqconfig.speakers(cfg); FPS = cfg["_show"].get("fps", 30); thr = cfg["mic_threshold_db"]
    E = json.load(open(os.path.join(work, "edl.json")))
    R = json.load(open(os.path.join(work, "review.json"))) if os.path.exists(os.path.join(work, "review.json")) else {}
    hand = {int(round(x * FPS)) for u in R.get("user_cuts", []) for x in (u["a"], u["b"])}
    hand |= {int(round(x * FPS)) for d in R.get("decisions", {}).values() if d.get("a2") is not None for x in (d["a2"], d["b2"])}
    db = {s: shift(load_db(os.path.join(work, s)), int(round(tqconfig.shift_s(cfg, s) * 100))) for s in S}
    def loud(f, s):
        i = int(round(f / FPS * 100)); w = db[s][max(0, i - 2):i + 3]
        return bool(w.size and w.max() > thr[s] + margin_db)
    segb = {x for ab in E["segments"] for x in ab}; ends = {E["segments"][0][0], E["segments"][-1][1]} if E["segments"] else set()
    out = [(f, s, "picture") for f in sorted(segb - hand - ends) for s in S if loud(f, s)]
    for s in S:
        out += [(f, s, "mic") for ab in E["audio"][s] for f in ab if f not in segb and f not in hand and loud(f, s)]
    return out


def load_words(cfg_path):
    """Words on the reference clock per speaker, via the pipeline's own loader."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tq"))
    import tqconfig, verbatim as VB
    cfg = tqconfig.load(cfg_path)
    return cfg, {s: VB.load(cfg, s) for s in tqconfig.speakers(cfg)}


if __name__ == "__main__":
    work, cfgp, showp = sys.argv[1:4]
    cfg, words = load_words(cfgp)
    out = check(work, json.load(open(cfgp, encoding="utf-8")), json.load(open(showp, encoding="utf-8")), words)
    print("\n".join(out) or "all invariants hold"); sys.exit(1 if out else 0)
