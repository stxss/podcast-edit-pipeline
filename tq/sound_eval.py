#!/usr/bin/env python3
"""Proof for tq/sound_events.py: score sound kinds against what the editor did with them on his own timeline.

    python tq/sound_eval.py EP06 EP08 EP09 [--dump]

The set: every wordless sound on a mic (loud over the mic threshold, none of its owner's words within 0.1 s, 0.12-3 s long)
that our EDL had in that mic's audio, under picture the editor kept. The editor's answer: he removed that audio (muted) or
kept it. Needs editor_truth in the episode config and sound_events.npz in the work dir.
Reports, per sound kind: how many, how many he removed; then the mute rules old vs new: precision (share of pre-ticked mutes
he removed too) and spared (sounds he kept that the old rule would have muted and the new one leaves alone).
"""
import os, sys, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tqconfig, truth as TR, sound_events as SE

HOP = 0.01

def islands(cfg):
    import detect as DT
    for k, v in tqconfig.show(cfg).get("detect", {}).items(): DT.P[k] = v
    if DT.P["nm_speakers"] is None: DT.P["nm_speakers"] = tqconfig.speakers(cfg)
    os.chdir(cfg["work"]); c = DT.Ctx(cfg, "edl.json")
    from vadlib import runs, close
    out = []
    for s in c.S:
        own = np.zeros(c.N, bool)
        for w in c.raw[s]:
            own[max(0, int((w["s"] - 0.1) / HOP)):int((w["e"] + 0.1) / HOP)] = True
        loud = close((c.db[s][:c.N] > c.thr[s] + DT.P["ns_margin_db"]) & ~own, 15)
        for a, b in runs(loud):
            A, B = a * HOP, b * HOP
            if not 0.12 <= B - A <= 3.0: continue
            other = c.talking(c.other(s), A, B, 0.15)
            peak = c.peak(s, A, B)
            out.append((s, A, B, other, peak))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("eps", nargs="+"); ap.add_argument("--dump", action="store_true")
    a = ap.parse_args()
    rows = []
    for ep in a.eps:
        cfg = tqconfig.load(ep); W = cfg["work"]
        if not os.path.exists(os.path.join(W, "sound_events.npz")): print(ep, "no sound_events.npz"); continue
        t = TR.load(cfg)
        isl = islands(cfg)
        SE.classify_spans(cfg, [(s, A, B) for s, A, B, _, _ in isl])      # each sound judged on its exact span
        for s, A, B, other, peak in isl:
            d = B - A
            if TR.overlap(A, B, t["my_audio"][s]) < 0.5 * d or TR.overlap(A, B, t["his_kept"]) < 0.5 * d: continue
            removed = TR.overlap(A, B, t["muted"][s]) >= 0.5 * d
            sc = SE.label(W, s, A, B)
            rows.append({"ep": ep, "spk": s, "a": round(A, 2), "b": round(B, 2), "other": other, "peak": round(float(peak), 1),
                         "removed": removed, "kind": SE.kind_of(sc), "content": SE.is_content(sc), "sc": sc})
    n = len(rows); print(f"{n} wordless sounds our edit kept under picture the editor kept ({sum(r['removed'] for r in rows)} he removed)\n")
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows: by[r["kind"]].append(r)
    print(f"{'kind':8} {'n':>4} {'removed':>8} {'kept':>5}  share removed")
    for k, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        rm = sum(r["removed"] for r in rs); print(f"{k:8} {len(rs):4} {rm:8} {len(rs) - rm:5}  {rm / len(rs):.0%}")
    # mute rules (the listener's mic while the other speaker talks: the case detect.py's noise mute covers)
    m = [r for r in rows if r["other"]]
    old = [r for r in m if r["peak"] >= 15 and r["b"] - r["a"] <= 1.2]                       # detect.py "cough/noise" pre-tick
    new = [r for r in old if not r["content"] and max(r["sc"][g] for g in ("cough", "sniff", "mouth", "click")) >= 0.2]   # detect.py's rule
    asked = [r for r in old if not r["content"] and r not in new]
    def pr(x): rm = sum(r["removed"] for r in x); return f"{len(x):4} pre-ticked, {rm:4} he removed too, precision {rm / max(1, len(x)):.0%}"
    print(f"\nlistener-mic sounds while the other speaker talks: {len(m)} ({sum(r['removed'] for r in m)} he removed)")
    print(f"  old rule (loud + short):            {pr(old)}")
    print(f"  new rule (... and positively cough/sniff/mouth/click): {pr(new)}")
    print(f"  asked instead (model can't name it):  {len(asked)} ({sum(r['removed'] for r in asked)} he removed)")
    spared = [r for r in old if r not in new and not r["removed"]]; lost = [r for r in old if r not in new and r["removed"]]
    print(f"  not pre-ticked any more: he kept: {len(spared)}   he removed (now asked or left): {len(lost)}")
    if a.dump:
        for r in sorted(rows, key=lambda r: (r["ep"], r["a"])):
            print(r["ep"], r["spk"], r["a"], r["b"], "REMOVED" if r["removed"] else "kept   ", r["kind"], r["sc"]["top"],
                  {k: v for k, v in r["sc"].items() if k not in ("top",) and v and v >= 0.1})
    json.dump(rows, open(os.path.join(cfg["work"], "sound_eval.json"), "w"), indent=0, default=lambda o: o.item() if hasattr(o, "item") else str(o))

if __name__ == "__main__":
    main()
