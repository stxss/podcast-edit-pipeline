# Golden-output harness: runs the deterministic part of the pipeline (build_edl, detect, make_plan, fades, tokens) on a
# FROZEN copy of real episodes and compares every output file with a recorded snapshot, byte for byte.
# The live work dirs are never written: inputs are copied to <snap>/<EP>/in once, each run works in a scratch copy.
#
#   python tests/golden.py freeze EP01 EP02     copy the inputs from the live work dirs (once; needs local.json)
#   python tests/golden.py record               run the pipeline, store outputs as the expected snapshot
#   python tests/golden.py check [--time]       run again, compare; exit 1 on any difference (prints the first diffs)
# Snapshot dir: $TQ_GOLDEN or <repo>/.golden (gitignored: it holds episode content).
import hashlib, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); TQ = os.path.join(ROOT, "tq")
SNAP = os.environ.get("TQ_GOLDEN") or os.path.join(ROOT, ".golden")
STEPS = [("build_edl", []), ("detect", []), ("make_plan", []), ("fades", []), ("tokens", [])]
OUT = ["edl.json", "detections.json", "plan.json", "fades.json", "tokens.json", "tokens.txt"]
SKIP_IN = set(OUT) | {"run_post.json", "verify.json", "render_check.json"}


def freeze(eps):
    sys.path.insert(0, TQ); import tqconfig
    for ep in eps:
        cfg = tqconfig.load(ep); W = cfg["work"]; dst = os.path.join(SNAP, ep, "in"); os.makedirs(dst, exist_ok=True)
        want = set()
        for key in ("transcripts", "transcripts_verbatim", "transcripts_unaligned"):
            want |= set((cfg.get(key) or {}).values())
        want |= {s + ".wav" for s in tqconfig.speakers(cfg)} | {"review.json"}
        et = cfg.get("editor_truth") or {}
        want |= {v for v in et.values() if isinstance(v, str) and v.endswith(".json")}
        for f in sorted(want):
            if f in SKIP_IN or not os.path.exists(os.path.join(W, f)): continue
            shutil.copy2(os.path.join(W, f), os.path.join(dst, f))
        raw = json.load(open(cfg["_path"], encoding="utf-8")); raw["work"] = "__WORK__"
        json.dump(raw, open(os.path.join(SNAP, ep, "episode.json"), "w", encoding="utf-8"), indent=1)
        shutil.copy2(os.path.join(cfg["_show_dir"], "show.json"), os.path.join(SNAP, ep, "show.json"))
        print("froze", ep, len(os.listdir(dst)), "input files")


def episodes(): return sorted(d for d in os.listdir(SNAP) if os.path.isdir(os.path.join(SNAP, d, "in")))


def run(ep, tq=TQ, timing=None):
    """Run the steps in a scratch dir; returns that dir."""
    base = os.path.join(SNAP, ep); scratch = os.path.join(base, "run"); work = os.path.join(scratch, "work")
    shutil.rmtree(scratch, ignore_errors=True); os.makedirs(os.path.join(scratch, "episodes"))
    try: os.symlink(os.path.join(base, "in"), work, target_is_directory=True); linked = True
    except OSError: linked = False
    if linked:   # outputs must not land in the frozen inputs: use a real dir with links to each input instead
        os.unlink(work)
    os.makedirs(work, exist_ok=True)
    for f in os.listdir(os.path.join(base, "in")):
        src = os.path.join(base, "in", f)
        try: os.link(src, os.path.join(work, f))          # hard link: no copy of the big wavs
        except OSError: shutil.copy2(src, os.path.join(work, f))
    cfg = json.load(open(os.path.join(base, "episode.json"), encoding="utf-8")); cfg["work"] = work.replace("\\", "/")
    cpath = os.path.join(scratch, "episodes", ep + ".json"); json.dump(cfg, open(cpath, "w", encoding="utf-8"), indent=1)
    shutil.copy2(os.path.join(base, "show.json"), os.path.join(scratch, "show.json"))
    env = dict(os.environ, PYTHONHASHSEED="0")
    for name, extra in STEPS:
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, os.path.join(tq, name + ".py"), cpath] + extra, cwd=os.path.dirname(tq), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        if timing is not None: timing.setdefault(name, []).append(time.perf_counter() - t0)
        if p.returncode: raise SystemExit(f"{ep} {name} failed:\n" + (p.stdout + p.stderr)[-3000:])
    return work


def norm(path):
    """Canonical bytes of an output: JSON re-dumped with sorted keys (formatting changes don't count), text as is.
    Absolute scratch paths never appear in outputs; if they did they'd differ between machines."""
    b = open(path, "rb").read()
    if path.endswith(".json"): return json.dumps(json.loads(b.decode("utf-8")), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return b.replace(b"\r\n", b"\n")


def first_diff(a, b, path=""):
    if type(a) != type(b): return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b: return f"{path}/{k}: only in {'expected' if k in a else 'got'}"
            d = first_diff(a[k], b[k], f"{path}/{k}")
            if d: return d
        return None
    if isinstance(a, list):
        if len(a) != len(b): return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d: return d
        return None
    return None if a == b else f"{path}: expected {a!r} got {b!r}"


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "freeze": return freeze(sys.argv[2:])
    tq = TQ
    if "--tq" in sys.argv: tq = os.path.abspath(sys.argv[sys.argv.index("--tq") + 1])
    timing = {}; bad = 0
    for ep in episodes():
        work = run(ep, tq, timing); exp = os.path.join(SNAP, ep, "expected")
        if cmd == "record":
            shutil.rmtree(exp, ignore_errors=True); os.makedirs(exp)
            for f in OUT: open(os.path.join(exp, f), "wb").write(norm(os.path.join(work, f)))
            print("recorded", ep, {f: hashlib.sha256(open(os.path.join(exp, f), "rb").read()).hexdigest()[:10] for f in OUT}); continue
        for f in OUT:
            got = norm(os.path.join(work, f)); want = open(os.path.join(exp, f), "rb").read()
            if got == want: continue
            bad += 1
            d = first_diff(json.loads(want), json.loads(got)) if f.endswith(".json") else "text differs"
            print(f"DIFF {ep} {f}: {d}")
        print(ep, "ok" if not bad else "DIFFERENT")
    if "--time" in sys.argv or cmd == "record":
        print("seconds per step (sum over episodes):", {k: round(sum(v), 2) for k, v in timing.items()}, "total", round(sum(sum(v) for v in timing.values()), 2))
    sys.exit(1 if bad else 0)


if __name__ == "__main__": main()
