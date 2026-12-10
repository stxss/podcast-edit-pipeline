# Timer for the post-transcription steps: runs each step N times as its own process (as run_post.py does) on a
# private COPY of an episode's work dir, and prints min / median per step and for the whole run_post.
#   python tq/bench.py <episode> [--n 5] [--scenario warm|review|cold] [--steps build_edl,detect,...] [--copy DIR]
#   warm    nothing changed since the last run (caches full)
#   review  the editor flipped --flips review decisions since the last run: the caches are put back to the state before
#           each timed run of verify_cuts / check_render / run_post, so every run does the same new work
#   cold    no caches (verify_cuts and check_render redo every cut / chunk)
#   --floor also times what no step can avoid: Python start, numpy / torch / faster-whisper import, model loads, wav reads
#   --hash  prints a sha1 per output file (check_render.json without its timing fields) to compare two code versions
# The real work dir is only read. Writes nothing into the repo.
import argparse, hashlib, json, os, shutil, statistics, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tqconfig

STEPS = ["build_edl", "detect", "make_plan", "tokens", "verify_cuts", "check_render"]
GPU = {"verify_cuts", "check_render", "align"}
OUT = ["edl.json", "detections.json", "plan.json", "fades.json", "tokens.json", "tokens.txt", "verify.json", "check_render.json"]
CACHES = ["verify_cache.json", "asr_cache.json"]


def copy_episode(ep, dst):
    """Work dir (minus the 48 kHz wavs nothing here reads), show.json and a config pointing at the copy."""
    cfg = tqconfig.load(ep); src = cfg["work"]
    work = os.path.join(dst, "work")
    if not os.path.isdir(work):
        shutil.copytree(src, work, ignore=shutil.ignore_patterns("*_48k.wav", "*.prev.json"))
    os.makedirs(os.path.join(dst, "episodes"), exist_ok=True)
    shutil.copy2(os.path.join(cfg["_show_dir"], "show.json"), os.path.join(dst, "show.json"))
    raw = json.load(open(cfg["_path"], encoding="utf-8")); raw["work"] = work.replace("\\", "/")
    cp = os.path.join(dst, "episodes", os.path.basename(cfg["_path"]))
    json.dump(raw, open(cp, "w", encoding="utf-8"), indent=1)
    return cp, work


def run(py, script, cp, extra=()):
    t0 = time.perf_counter()
    p = subprocess.run([py, os.path.join(HERE, script), cp, *extra], capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    if p.returncode: sys.exit(f"{script} failed:\n" + (p.stdout + p.stderr)[-3000:])
    return dt, p.stdout


def flip(work, k):
    """Flip k review decisions, spread over the episode: det keep->cut and edl cut->keep, alternating."""
    p = os.path.join(work, "review.json"); R = json.load(open(p, encoding="utf-8"))
    det = sorted((d["a"], i) for i, d in R["decisions"].items() if d["group"] == "det" and d["action"] == "keep")
    edl = sorted((d["a"], i) for i, d in R["decisions"].items() if d["group"] == "edl" and d["action"] == "cut" and d.get("a2") is None)
    picked = []
    for j in range(k):
        pool, act = (det, "cut") if j % 2 == 0 else (edl, "keep")
        if pool:
            a, i = pool[(len(pool) * (2 * j + 1)) // (2 * k)]; R["decisions"][i]["action"] = act; picked.append((i, act))
    json.dump(R, open(p, "w", encoding="utf-8"), indent=1)
    return picked


def digest(work):
    out = {}
    for f in OUT:
        p = os.path.join(work, f)
        if not os.path.exists(p): continue
        b = open(p, "rb").read()
        if f == "check_render.json":
            d = json.loads(b); [d.pop(k, None) for k in ("seconds", "asr_seconds")]; b = json.dumps(d, sort_keys=True).encode()
        out[f] = hashlib.sha1(b).hexdigest()[:12]
    return out


def floor(n):
    py, gpy = sys.executable, tqconfig.gpu_python()
    probes = [("python start", py, "pass"), ("import numpy", py, "import numpy"),
              ("import torch", gpy, "import torch"), ("import torch + cuda init", gpy, "import torch; torch.zeros(1).cuda()"),
              ("load MMS_FA on GPU", gpy, "import torch; from torchaudio.pipelines import MMS_FA as b; b.get_model(with_star=False).to('cuda')"),
              ("import faster_whisper", gpy, "import faster_whisper"),
              ("load whisper turbo on GPU", gpy, f"import sys; sys.path.insert(0, {HERE!r}); import asr_whisper as A; A.faster_model('mobiuslabsgmbh/faster-whisper-large-v3-turbo')")]
    rows = []
    for name, p, code in probes:
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); r = subprocess.run([p, "-c", code], capture_output=True, text=True)
            ts.append(time.perf_counter() - t0)
            if r.returncode: ts = None; break
        rows.append((name, ts))
    return rows


def table(rows):
    print("| step | runs | min s | median s |\n|---|---|---|---|")
    for name, ts in rows:
        if ts: print(f"| {name} | {len(ts)} | {min(ts):.2f} | {statistics.median(ts):.2f} |")
        else: print(f"| {name} | - | failed | |")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("episode"); ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--scenario", default="warm", choices=["warm", "review", "cold"]); ap.add_argument("--flips", type=int, default=5)
    ap.add_argument("--steps", default=",".join(STEPS)); ap.add_argument("--no-run-post", action="store_true")
    ap.add_argument("--copy", help="folder for the work-dir copy (reused if it exists; default: a new temp folder)")
    ap.add_argument("--floor", action="store_true"); ap.add_argument("--hash", action="store_true"); ap.add_argument("--json")
    a = ap.parse_args()
    if a.floor:
        rows = floor(a.n); table(rows)
        if a.json: json.dump({"floor": rows}, open(a.json, "w"), indent=1)
        return
    dst = a.copy or tempfile.mkdtemp(prefix="tqbench_"); cp, work = copy_episode(a.episode, dst)
    py, gpy = sys.executable, tqconfig.gpu_python(); chk = os.path.join(work, "check")
    os.makedirs(chk, exist_ok=True)
    for st in ("build_edl", "detect"): run(py, st + ".py", cp)          # edl / detections current with the copied review
    run(gpy, "verify_cuts.py", cp); run(gpy, "check_render.py", cp)    # caches full for this review
    if a.scenario == "review":
        print("flipped:", flip(work, a.flips), file=sys.stderr)
        for st in ("build_edl", "detect"): run(py, st + ".py", cp)
    saved = {c: open(os.path.join(chk, c), "rb").read() for c in CACHES if os.path.exists(os.path.join(chk, c))}
    for c, v in saved.items(): open(os.path.join(dst, "start_" + c), "wb").write(v)   # to replay a run by hand: copy back to work/check
    def reset():
        for c in CACHES:
            p = os.path.join(chk, c)
            if a.scenario == "cold": (os.remove(p) if os.path.exists(p) else None)
            elif c in saved: open(p, "wb").write(saved[c])
    rows = []
    for st in a.steps.split(","):
        ts = []
        for _ in range(a.n):
            if st in GPU: reset()
            ts.append(run(gpy if st in GPU else py, st + ".py", cp)[0])
        rows.append((st, ts)); print(f"  {st}: min {min(ts):.2f} median {statistics.median(ts):.2f}", file=sys.stderr, flush=True)
    if not a.no_run_post:
        ts = []
        for _ in range(a.n): reset(); ts.append(run(py, "run_post.py", cp, ["--no-align"])[0])
        rows.append(("run_post --no-align (wall)", ts))
    print(f"\n{a.episode}, scenario {a.scenario}" + (f" ({a.flips} review decisions flipped)" if a.scenario == "review" else "") + f", copy in {dst}")
    table(rows)
    if a.hash: print(json.dumps(digest(work), indent=1))
    if a.json: json.dump({"scenario": a.scenario, "rows": rows, "hash": digest(work)}, open(a.json, "w"), indent=1)


if __name__ == "__main__": main()
