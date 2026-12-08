# Source time -> TIMELINE time of the placed sequence (what the editor sees in Premiere), from <work>/plan.json.
# Usage: python tq/tltime.py <EP> <seconds> [<seconds> ...]      (seconds on the reference speaker's clock, as in
#        tokens / edl / detections / review times)
#        python tq/tltime.py <EP> --word "some words"             (finds the words in the transcript first)
# Every time told to the editor must come from here (or from the panel / markers), never from source seconds or from
# summing kept segments: the cold open, intro and placement shifts sit in front of the show.
import json, os, sys, re, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tqconfig


def mapping(cfg, timeline=None):
    """[(ref_frame_in, timeline_frame_start, duration, item)] of every dialogue clip, with the clip's sync offset removed.
    From plan.json (the placement as the pipeline laid it), or from `timeline`: a ppro_read_timeline dump of the
    episode's sequence as it is now, with the editor's own cuts (clips matched by the subclip names in
    premiere.items)."""
    off = cfg["sync"]["offsets_frames"] or {}
    out = []
    if timeline is None:
        P = json.load(open(os.path.join(cfg["work"], "plan.json")))
        for c in P["clips"]:
            if c["item"] in off:                               # dialogue clips only (speaker video/audio items)
                out.append((c["i"] - off[c["item"]], c["s"], c["d"], c["item"]))
        return P["fps"], sorted(out, key=lambda x: x[1])
    key = {v: k for k, v in ((cfg.get("premiere") or {}).get("items") or {}).items()}
    for tr in (timeline.get("video") or []) + (timeline.get("audio") or []):
        for c in tr.get("clips") or []:
            k = key.get(c.get("name"))
            if k in off and not (c.get("disabled") or c.get("dis")):
                out.append((c["in"] - off[k], c["s"], c["e"] - c["s"], k))
    return timeline.get("fps") or 30, sorted(out, key=lambda x: x[1])


def to_timeline(cfg, t, M=None):
    """Timeline seconds where source second t plays, or None if t was cut (then: (None, next timeline second)).
    M: mapping() result to use (default: from plan.json). A moment that plays twice (the cold open repeats a line of
    the show) maps to its LAST place, the one inside the show."""
    fps, M = M or mapping(cfg)
    f = t * fps; hit = None; nxt = None
    for i, s, d, _ in M:
        if i <= f < i + d:
            x = (s + (f - i)) / fps
            if hit is None or x > hit: hit = x
        elif i > f and (nxt is None or i - f < nxt[0] or (i - f == nxt[0] and s / fps > nxt[1])): nxt = (i - f, s / fps)
    if hit is not None: return hit, None
    return None, (nxt[1] if nxt else None)


def fmt(x):
    if x is None: return "-"
    m, s = divmod(x, 60); h, m = divmod(int(m), 60)
    return (f"{h}:{m:02d}:{s:05.2f}" if h else f"{m}:{s:05.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("episode"); ap.add_argument("t", nargs="*", type=float); ap.add_argument("--word")
    a = ap.parse_args(); cfg = tqconfig.load(a.episode)
    ts = list(a.t)
    if a.word:
        import verbatim as VB
        norm = lambda x: re.sub(r"[^a-z0-9%']", "", x.lower()); want = [norm(x) for x in a.word.split()]
        ws = sorted(sum((VB.load(cfg, s) for s in tqconfig.speakers(cfg)), []), key=lambda w: w["s"])
        for k in range(len(ws)):
            if [norm(w["raw"]) for w in ws[k:k + len(want)]] == want: ts.append(ws[k]["s"]); print(f"'{a.word}' at source {ws[k]['s']:.2f} ({ws[k]['spk']})")
    for t in ts:
        tl, nxt = to_timeline(cfg, t)
        print(f"source {fmt(t)} -> timeline {fmt(tl)}" if tl is not None else f"source {fmt(t)} -> cut (the edit continues at timeline {fmt(nxt)})")
