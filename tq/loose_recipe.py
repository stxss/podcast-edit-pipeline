# Turn a hand-built intro or outro on a timeline into a recipe for show.json (premiere.intro.loose / premiere.outro.loose),
# so the pipeline can place the same loose clips (no nested sequence) on every episode.
#   1. dump the timeline that holds the hand-built version:
#        ppro_read_timeline {sequence, effects:true, keyframes:true, transitions:true, out_file:<dump.json>}
#   2. python tq/loose_recipe.py <dump.json> --tracks V13 A3 A4 --anchor <frame> [--from <frame>] [--to <frame>]
#      --anchor  the timeline frame of the dump that is the reference point: the end of the cold open for an intro,
#                the end of the show (last frame of talk + 1) for an outro. A negative number counts from the dump's end.
#      --from/--to  only this part of the timeline (clips crossing the border are trimmed, a fade loses the part outside)
#   Prints {"clips":[...]}: paste it as "loose" (add "offset" to shift the whole block).
# A clip: item (project item name), track, at (frames from the anchor), in/out (source frames), effects (added effects with
# every value; built-in ones only where they differ from the default; keyframe times are source frames), fades
# ([{edge:"start"|"end", frames, name}] from the transitions that touch the clip's edges).
import argparse, json

BUILT_IN = {"AE.ADBE Opacity": {"Opacity": 100}, "AE.ADBE Motion": {"Position": [0.5, 0.5], "Scale": 100, "Rotation": 0},
            "Internal Volume Stereo": {"Level": 0.17782793939113617}, "Internal Volume Mono": {"Level": 0.17782793939113617}}


def usable(v): return isinstance(v, (int, float, bool)) or (isinstance(v, list) and len(v) == 2) or (isinstance(v, dict) and "keyframes" in v)


def same(v, d): return v == d or (isinstance(v, (int, float)) and isinstance(d, (int, float)) and abs(v - d) < 1e-6)


def effects(chain):
    out = []
    for e in chain or []:
        m = e.get("match", "")
        if m in BUILT_IN:
            p = {k: v for k, v in e["params"].items() if k in BUILT_IN[m] and usable(v) and not same(v, BUILT_IN[m][k])}
            if p: out.append({"match": m, "name": e.get("name"), "built_in": True, "params": p})
        elif not m.startswith("Internal "):
            out.append({"match": m, "name": e.get("name"), "params": {k: v for k, v in e["params"].items() if usable(v)}})
    return out


def recipe(d, tracks, anchor, lo=None, hi=None):
    end = d["end"]; anchor = anchor if anchor >= 0 else end + anchor
    lo = 0 if lo is None else lo; hi = end if hi is None else hi; clips = []
    for t in d["video"] + d["audio"]:
        if t["track"] not in tracks: continue
        for c in t["clips"]:
            s, e = max(c["s"], lo), min(c["e"], hi)
            if e <= s: continue
            r = {"item": c["name"], "track": t["track"], "at": s - anchor, "in": c["in"] + (s - c["s"]), "out": c["out"] - (c["e"] - e)}
            fx = effects(c.get("effects"))
            if fx: r["effects"] = fx
            fades = []
            for x in t.get("transitions", []):
                xs, xe = max(x["s"], lo), min(x["e"], hi)
                if xe <= xs: continue
                if x["s"] <= c["s"] <= x["e"] and xe > s: fades.append({"edge": "start", "frames": xe - s, "name": x["name"]})
                elif x["s"] <= c["e"] <= x["e"] and xs < e: fades.append({"edge": "end", "frames": e - xs, "name": x["name"]})
            if fades: r["fades"] = fades
            clips.append(r)
    return {"clips": clips}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dump"); ap.add_argument("--tracks", nargs="+", required=True)
    ap.add_argument("--anchor", type=int, required=True); ap.add_argument("--from", dest="lo", type=int, default=None); ap.add_argument("--to", dest="hi", type=int, default=None)
    a = ap.parse_args()
    print(json.dumps(recipe(json.load(open(a.dump, encoding="utf-8")), set(a.tracks), a.anchor, a.lo, a.hi), indent=1))
