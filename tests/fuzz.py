# Random-episode fuzzer: python tests/fuzz.py [first_seed] [count]   -> runs the pipeline on synthetic episodes and
# checks every invariant in tests/invariants.py. Prints each seed that breaks one (rerun a seed to reproduce).
import json, os, shutil, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); TQ = os.path.join(os.path.dirname(HERE), "tq"); sys.path.insert(0, HERE)
import synth, invariants
STEPS = ["build_edl", "detect", "make_plan", "fades", "tokens"]

def run_seed(seed, keep=False, cut=None, want="violations"):
    """cut = overrides for show.json "cut" (e.g. {"edge_repair_out": 0, "edge_repair_in": 0} turns the edge repair off).
    want="loud": return (loud edges, kept frames) instead of the invariant violations."""
    root = tempfile.mkdtemp(prefix=f"tqfuzz{seed}_")
    try:
        cp, sp, work = synth.make(seed, root)
        if cut:
            sh = json.load(open(sp)); sh["cut"].update(cut); json.dump(sh, open(sp, "w"), indent=1)
        for st in STEPS:
            p = subprocess.run([sys.executable, os.path.join(TQ, st + ".py"), cp], capture_output=True, text=True, encoding="utf-8", errors="replace")
            if p.returncode: return [f"CRASH {st}: " + (p.stderr or p.stdout).strip().splitlines()[-1][:300]]
        if want == "loud":
            return invariants.loud_edges(work, cp), sum(b - a for a, b in json.load(open(os.path.join(work, "edl.json")))["segments"])
        cfg, words = invariants.load_words(cp)
        return invariants.check(work, json.load(open(cp)), json.load(open(sp)), words)
    finally:
        if not keep: shutil.rmtree(root, ignore_errors=True)

if __name__ == "__main__":
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 0; n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    t0 = time.time(); fails = {}
    for seed in range(a, a + n):
        bad = run_seed(seed)
        if bad: fails[seed] = bad; print(f"seed {seed}: {len(bad)} violation(s)"); [print("   ", b[:260]) for b in bad[:4]]
    kinds = {}
    for b in fails.values():
        for x in b: kinds[x.split(":")[0]] = kinds.get(x.split(":")[0], 0) + 1
    print(f"{n} episodes, {len(fails)} with violations, {time.time() - t0:.0f} s; by invariant: {kinds}")
