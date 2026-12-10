# Everything after transcription in one command, in dependency order, independent steps in parallel, each step timed.
#   python tq/run_post.py episodes/EPxx.json [--from build] [--no-align] [--no-render-check]
#   align (GPU)  ->  build_edl  ->  { detect -> verify (GPU) } || { check_render (GPU) } || make_plan (+ fades.json)
#   then tokens.py (for the editorial agent / panel) runs alongside.
# GPU steps use the GPU Python (torch, torchaudio, faster-whisper); the rest use this Python. They start together with
# build_edl (--warm): torch and the models load (3-6 s) while build_edl / detect run, and their work begins when they are
# told "go" (their inputs are written). A GPU step's time below counts from its "go".
import json, os, subprocess, sys, time, argparse
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); import tqconfig

def start(py, script, cfg, warm=False):
    return subprocess.Popen([py, os.path.join(HERE, script), cfg] + (["--warm"] if warm else []), cwd=ROOT,
                            stdin=subprocess.PIPE if warm else None, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")

def run(name, py, script, cfg, log, p=None):
    """Run a step, or tell its pre-started (--warm) process p to go, and wait for it."""
    t0 = time.time()
    out, err = p.communicate("go\n") if p else (p := start(py, script, cfg)).communicate()
    dt = time.time() - t0
    tail = [l for l in (out + err).splitlines() if l.strip() and "Warning" not in l and "warn(" not in l][-3:]
    log.append((name, round(dt, 1), p.returncode, tail))
    print(f"  {name:13s} {dt:6.1f} s  {'ok' if p.returncode == 0 else 'FAILED'}  {tail[-1][:110] if tail else ''}", flush=True)
    for l in err.splitlines():
        if l.startswith("WARNING:"): print(f"  {name:13s} {l}", flush=True)   # e.g. a show start/end inside a word
    if p.returncode: raise SystemExit(f"{name} failed:\n" + "\n".join((out + err).splitlines()[-25:]))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--no-render-check", action="store_true")
    a = ap.parse_args(); cfg = a.config; gpy, py = tqconfig.gpu_python(), sys.executable; log = []; t0 = time.time()
    if not a.no_align: run("align", gpy, "align.py", cfg, log)
    # what every wordless sound is (laugh / cough / breath / clicks / clipping): once per episode, the source audio never changes;
    # the mic gate (build_edl) and the detector read it
    if not os.path.exists(os.path.join(tqconfig.load(cfg)["work"], "sound_events.npz")): run("sound_events", gpy, "sound_events.py", cfg, log)
    warm = {"verify_cuts": start(gpy, "verify_cuts.py", cfg, True)}
    if not a.no_render_check: warm["check_render"] = start(gpy, "check_render.py", cfg, True)
    try:
        run("build_edl", py, "build_edl.py", cfg, log)
        def chain_detect(): run("detect", py, "detect.py", cfg, log); run("verify_cuts", gpy, "verify_cuts.py", cfg, log, warm["verify_cuts"])
        jobs = [chain_detect, lambda: run("make_plan", py, "make_plan.py", cfg, log), lambda: run("tokens", py, "tokens.py", cfg, log)]
        if not a.no_render_check: jobs.append(lambda: run("check_render", gpy, "check_render.py", cfg, log, warm["check_render"]))
        with ThreadPoolExecutor(len(jobs)) as ex:
            for f in [ex.submit(j) for j in jobs]: f.result()
    finally:
        for p in warm.values():
            if p.poll() is None and p.stdin and not p.stdin.closed: p.kill()   # a step before it failed: never told to go
    total = time.time() - t0; serial = sum(x[1] for x in log)
    print(f"done in {total:.0f} s (steps add up to {serial:.0f} s; parallel saved {serial - total:.0f} s)")
    W = tqconfig.load(cfg)["work"]
    json.dump({"total_s": round(total, 1), "steps": [{"step": n, "s": s} for n, s, _, _ in log]}, open(os.path.join(W, "run_post.json"), "w"), indent=1)

if __name__ == "__main__": main()
