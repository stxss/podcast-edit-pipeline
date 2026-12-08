# Markers the editor's cuts deleted: Premiere drops a marker when its frame is ripple-deleted. Finds every plan.json
# marker missing from the editor's timeline dump and maps it, through the source clock, to where that moment (or the
# next kept frame) sits in the edited timeline. Writes <work>/markers_restore.json ({name,start,dur,color}, seconds)
# for ppro_add_markers / ppro_set_markers_from_json.
# Usage: python tq/restore_markers.py <EP> <timeline dump in the work dir (ppro_read_timeline out_file, markers:true)>
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tqconfig

cfg = tqconfig.load(sys.argv[1]); W = cfg["work"]; off = cfg["sync"]["offsets_frames"]
P = json.load(open(os.path.join(W, "plan.json"))); T = json.load(open(os.path.join(W, sys.argv[2])))
FPS = P["fps"]; inv = {v: k for k, v in P["spec"]["names"].items() if k in off}
plan_clips = [c for c in P["clips"] if c["item"] in off]
his = [(cl["in"] - off[inv[cl["name"]]], cl["s"], cl["e"] - cl["s"]) for tr in T["video"] + T["audio"] for cl in tr["clips"] if cl["name"] in inv]


def plan_to_ref(t):
    f = t * FPS
    for c in plan_clips:
        if c["s"] <= f < c["s"] + c["d"]: return c["i"] - off[c["item"]] + (f - c["s"])
    return None


def ref_to_his(r):
    best = None
    for i, s, d in his:
        if i <= r < i + d: return (s + (r - i)) / FPS
        if i > r and (best is None or i - r < best[0]): best = (i - r, s / FPS)
    return best[1] if best else None


have = {m["name"] for m in T.get("markers", [])}
out = []
for m in P["markers"]:
    if m["name"] in have: continue
    r = plan_to_ref(m["start"])
    if r is None: print("not on a dialogue clip, skipped:", m["name"]); continue
    t = ref_to_his(r); e = ref_to_his(plan_to_ref(m["start"] + m["dur"] - 1 / FPS)) if m["dur"] else None
    out.append(dict(name=m["name"], start=round(t, 3), dur=round(e - t, 3) if e else 0, color=m["color"]))
    print(f"{m['name'][:60]}: plan {m['start']:.2f} s -> edited timeline {t:.2f} s")
json.dump(out, open(os.path.join(W, "markers_restore.json"), "w"), indent=1)
print(len(out), "markers to restore -> markers_restore.json")
