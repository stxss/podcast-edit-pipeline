# Whisper transcription that runs on any machine: mlx-whisper on Apple Silicon Macs (GPU through MLX),
# faster-whisper everywhere else (NVIDIA GPU if there is one, else CPU). Same output format as the other engines.
#   python tq/asr_whisper.py <EP> [--engine auto|mlx|faster] [--model turbo|large-v3] [--vad auto|batched|own|builtin|none]
#                            [--out-dir bake] [--name NAME] [--on local|pc|auto]
# --on pc runs it on another machine over SSH (e.g. a Mac sending the job to an NVIDIA PC) and copies the result into
# this machine's work folder through the shared media folder; auto = the PC if it answers, else here. Default: local.json
# "asr_on", else local. Needs local.json "pc": {"ssh": host, "repo": pipeline folder there, "python": its Python,
# "share_root": its media_root as mounted here}; the episode's work path must be relative to media_root on both sides.
# Writes <work>/<id>_tr_whisper.json per speaker (or <out-dir>/<name>_<id>.json) - then set "transcripts_unaligned" to
# them in the episode config and run tq/run_post.py (align.py fixes the word times from the sound).
#
# Settings = the best plain-Whisper result of a transcription bake-off on a real episode: large-v3-turbo, a prompt
# full of fillers (keeps most um/uh), word timestamps, no conditioning on earlier text, and voice detection so
# Whisper never sees long silences (it hallucinates there). faster-whisper's own voice detector isn't available in
# mlx-whisper, so by default both engines use this script's own: each mic records one speaker up close, so its level
# against the speaker's mic_threshold_db is a reliable speech detector; everything else is replaced by silence
# (timestamps stay unchanged).
# Install: Mac  -> pip install mlx-whisper        Windows/Linux -> pip install faster-whisper (+ CUDA torch for GPU)
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tqconfig
from vadlib import runs, close
from audio import load_pcm

PROMPT = "Um, uh, so, like, you know, I- I mean, uh, we- we were, um, yeah."
MODELS = {"mlx": {"turbo": "mlx-community/whisper-large-v3-turbo", "large-v3": "mlx-community/whisper-large-v3-mlx"},
          "faster": {"turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "large-v3": "large-v3"}}
SR = 16000


def pick_engine(want):
    if want != "auto": return want
    import platform, importlib.util
    if sys.platform == "darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx_whisper"): return "mlx"
    if importlib.util.find_spec("faster_whisper"): return "faster"
    if importlib.util.find_spec("mlx_whisper"): return "mlx"
    sys.exit("no Whisper engine: pip install mlx-whisper (Apple Silicon) or faster-whisper")


def speech_only(x, thr_db):
    """Keep the stretches where this mic is above its speaker threshold (gaps < 1 s bridged, 0.3 s padding); zero the rest."""
    k = len(x) // 160
    db = 20 * np.log10(np.sqrt((x[:k * 160].reshape(k, 160) ** 2).mean(1)) + 1e-6)
    if thr_db is None: thr_db = max(np.percentile(db, 10) + 15, np.percentile(db, 95) - 30)
    v = close(db > thr_db, 100)
    keep = np.zeros(len(x), bool); kept = 0.0
    for a, b in runs(v):
        if (b - a) < 15: continue                       # < 0.15 s: a click, not a word
        a0, b0 = max(0, (a - 30) * 160), min(len(x), (b + 30) * 160)
        keep[a0:b0] = True
    y = np.where(keep, x, 0.0).astype(np.float32)
    return y, keep.mean()


def faster_model(model_id):
    """A faster-whisper model on the NVIDIA GPU if there is one (float16), else the CPU (int8)."""
    if os.name == "nt":
        try:   # ctranslate2 needs cuBLAS/cuDNN; torch ships them (found without importing torch, which takes 3 s)
            import importlib.util; d = os.path.join(importlib.util.find_spec("torch").submodule_search_locations[0], "lib"); os.add_dll_directory(d); os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        except Exception: pass
    from faster_whisper import WhisperModel
    try:
        import ctranslate2; dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception: dev = "cpu"
    return WhisperModel(model_id, device=dev, compute_type="float16" if dev == "cuda" else "int8")


def transcribe(engine, model_id, audio, vad):
    t0 = time.time()
    if engine == "mlx":
        import mlx_whisper
        r = mlx_whisper.transcribe(audio, path_or_hf_repo=model_id, language="en", word_timestamps=True,
                                   initial_prompt=PROMPT, condition_on_previous_text=False, verbose=None)
        segs = [{"start": s["start"], "end": s["end"], "text": s["text"].strip(),
                 "words": [{"start": w["start"], "end": w["end"], "word": w["word"].strip(), "prob": w.get("probability", 0)} for w in s.get("words", [])]}
                for s in r["segments"]]
    else:
        m = faster_model(model_id)
        if vad == "batched":
            # faster-whisper's batched pipeline: its voice detector cuts the file into <= 30 s chunks that are decoded
            # 16 at a time, each with the filler prompt. Measured on a 45-minute two-mic episode (RTX 5090): 6 s per mic
            # instead of ~25 s, and more fillers kept than the one-pass mode (the prompt reaches every chunk).
            from faster_whisper import BatchedInferencePipeline
            # voice detection threshold 0.3 (default 0.5): quiet "uh"s reach the model; 86% -> 90% of the real fillers
            it, _ = BatchedInferencePipeline(model=m).transcribe(audio, language="en", batch_size=16, word_timestamps=True,
                                                                 initial_prompt=PROMPT, condition_on_previous_text=False,
                                                                 vad_parameters={"threshold": 0.3})
        else:
            it, _ = m.transcribe(audio, language="en", word_timestamps=True, vad_filter=(vad == "builtin"),
                                 initial_prompt=PROMPT, condition_on_previous_text=False)
        segs = [{"start": s.start, "end": s.end, "text": s.text.strip(),
                 "words": [{"start": w.start, "end": w.end, "word": w.word.strip(), "prob": w.probability} for w in (s.words or [])]} for s in it]
    for s in segs:
        s["start"], s["end"] = round(s["start"], 3), round(s["end"], 3)
        for w in s["words"]: w["start"], w["end"], w["prob"] = round(w["start"], 3), round(w["end"], 3), round(float(w["prob"]), 3)
    return segs, time.time() - t0


FILLERS = {"um", "uh", "mm", "hmm", "mhm", "erm", "ah", "oh"}


def frame_db(x):
    k = len(x) // 160
    return 20 * np.log10(np.sqrt((x[:k * 160].reshape(k, 160) ** 2).mean(1)) + 1e-6)


def holes(segs, db, thr_db, min_tok=2.0, min_gap=3.0, loud=0.5):
    """Windows (s) where Whisper dropped speech: a '-'/filler token >= min_tok s long, or a stretch >= min_gap s with no
    word, either one over audio that is above the speaker threshold for >= `loud` of its 10 ms frames.
    (EP09: 20 s of one speaker came back as one '-' token plus a 9 s 'Mm'.)"""
    if thr_db is None: thr_db = max(np.percentile(db, 10) + 15, np.percentile(db, 95) - 30)
    above = lambda a, b: (db[int(a * 100):int(b * 100)] > thr_db).mean() if b > a else 0.0
    W = sorted((w for s in segs for w in s["words"]), key=lambda w: w["start"])
    out = []
    for w in W:
        t = w["word"].lower().strip(" .,!?-…")
        if w["end"] - w["start"] >= min_tok and (t == "" or t in FILLERS) and above(w["start"], w["end"]) >= loud:
            out.append([w["start"], w["end"]])
    edges = [0.0] + [x for w in W for x in (w["start"], w["end"])] + [len(db) / 100]
    for a, b in zip(edges[0::2], edges[1::2]):   # gaps: before the first word, between words, after the last
        if b - a >= min_gap and above(a, b) >= loud: out.append([a, b])
    out.sort(); merged = []
    for a, b in out:
        if merged and a <= merged[-1][1] + 1.0: merged[-1][1] = max(merged[-1][1], b)
        else: merged.append([a, b])
    return merged


def redo_holes(engine, model_id, x, segs, db, thr_db, pad=1.0):
    """Transcribe each dropped window again on its own and splice the result in when it holds more real words."""
    real = lambda ws: sum(1 for w in ws if w["word"].lower().strip(" .,!?-…") not in FILLERS | {""})
    log = []
    for a, b in holes(segs, db, thr_db):
        a0, b0 = max(0.0, a - pad), min(len(x) / SR, b + pad)
        new, _ = transcribe(engine, model_id, x[int(a0 * SR):int(b0 * SR)], "none")
        for s in new:
            s["start"], s["end"] = round(s["start"] + a0, 3), round(s["end"] + a0, 3)
            for w in s["words"]: w["start"], w["end"] = round(w["start"] + a0, 3), round(w["end"] + a0, 3)
        inside = lambda w: w["end"] > a and w["start"] < b
        old_w = [w for s in segs for w in s["words"] if inside(w)]
        new_w = [w for s in new for w in s["words"] if inside(w)]
        if real(new_w) <= real(old_w): log.append((a, b, real(old_w), real(new_w), False)); continue
        for s in segs: s["words"] = [w for w in s["words"] if not inside(w)]
        segs = [s for s in segs if s["words"]]
        for s in new:
            s["words"] = [w for w in s["words"] if inside(w)]
            if s["words"]: s["start"], s["end"] = s["words"][0]["start"], s["words"][-1]["end"]; s["text"] = " ".join(w["word"] for w in s["words"]); s["redo"] = True; segs.append(s)
        segs.sort(key=lambda s: s["start"]); log.append((a, b, real(old_w), real(new_w), True))
    return segs, log


def out_name(a, spk):
    return os.path.join(a.out_dir, f"{a.name or 'whisper-' + a.model}_{spk}.json") if a.out_dir else f"{spk}_tr_whisper.json"


def ssh_cmd(pc, *cmd):
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", pc["ssh"], *cmd]


def pc_reachable(pc):
    import subprocess
    try: return subprocess.run(ssh_cmd(pc, "exit"), capture_output=True, timeout=20).returncode == 0
    except Exception: return False


def remote_command(a, pc, episode):
    """The Windows (cmd.exe) command line that runs this script on the PC with the same options."""
    args = [episode, "--model", a.model, "--vad", a.vad]   # no --on: the PC transcribes locally (older copies lack the flag)
    if a.out_dir: args += ["--out-dir", a.out_dir]
    if a.name: args += ["--name", a.name]
    if a.speakers: args += ["--speakers", *a.speakers]
    q = lambda s: '"' + str(s).replace('"', '') + '"'
    return f'cd /d {q(pc["repo"])} && {q(pc["python"])} tq/asr_whisper.py ' + " ".join(q(x) for x in args)


def run_on_pc(a, cfg, pc):
    import shutil, subprocess
    rel = (cfg.get("_unresolved") or {}).get("work")
    if not rel or os.path.isabs(os.path.expanduser(rel)):
        sys.exit("--on pc: the episode's work path must be relative to media_root (it is looked up on the PC the same way)")
    share = os.path.expanduser(pc["share_root"])
    if not os.path.isdir(share): sys.exit(f"--on pc: {share} is not mounted (the PC's media folder)")
    episode = cfg.get("episode") or os.path.splitext(os.path.basename(a.episode))[0]
    t0 = time.time()
    for spk in a.speakers or tqconfig.speakers(cfg):   # the PC needs the 16 kHz wavs: send any it doesn't have yet
        src, dst = os.path.join(cfg["work"], spk + ".wav"), os.path.join(share, rel, spk + ".wav")
        if os.path.isfile(src) and not os.path.isfile(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(src, dst)
            print(f"{spk}.wav sent to the PC ({os.path.getsize(dst) / 1e6:.0f} MB)", flush=True)
    print(f"transcribing {episode} on the PC ({pc['ssh']})", flush=True)
    r = subprocess.run(ssh_cmd(pc, remote_command(a, pc, episode)))
    if r.returncode: sys.exit(f"--on pc: the PC run failed (exit {r.returncode})")
    W = cfg["work"]
    for spk in a.speakers or tqconfig.speakers(cfg):
        src, dst = os.path.join(share, rel, out_name(a, spk)), os.path.join(W, out_name(a, spk))
        if not os.path.isfile(src): sys.exit(f"--on pc: {src} not found after the PC run")
        if os.path.exists(dst) and os.path.samefile(src, dst): continue
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(src, dst)
        print(f"{spk}: copied -> {dst}", flush=True)
    print(f"done on the PC in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("episode"); ap.add_argument("--engine", default="auto", choices=("auto", "mlx", "faster"))
    ap.add_argument("--model", default="turbo", choices=("turbo", "large-v3")); ap.add_argument("--vad", default="auto", choices=("auto", "batched", "own", "builtin", "none"))
    ap.add_argument("--out-dir", default=None); ap.add_argument("--name", default=None); ap.add_argument("--speakers", nargs="*")
    ap.add_argument("--no-redo", action="store_true", help="skip re-transcribing windows where Whisper dropped loud speech")
    ap.add_argument("--on", default=None, choices=("local", "pc", "auto"), help="where to transcribe (default: local.json asr_on, else local)")
    a = ap.parse_args()
    cfg = tqconfig.load(a.episode); W = cfg["work"]
    on, pc = a.on or tqconfig.local().get("asr_on") or "local", tqconfig.local().get("pc")
    if on != "local":
        if not pc: sys.exit('--on pc needs "pc" in local.json (ssh, repo, python, share_root)')
        if on == "pc" or pc_reachable(pc): return run_on_pc(a, cfg, pc)
        print(f"PC ({pc['ssh']}) not reachable: transcribing here", flush=True)
    eng = pick_engine(a.engine)
    if a.vad == "auto":   # batched on an NVIDIA GPU (fastest, most fillers), else this script's own voice detection
        a.vad = "own"
        if eng == "faster":
            try:
                import ctranslate2
                if ctranslate2.get_cuda_device_count() > 0: a.vad = "batched"
            except Exception: pass
    if eng == "mlx" and a.vad in ("builtin", "batched"): sys.exit(f"--vad {a.vad} exists only in faster-whisper")
    mid = MODELS[eng][a.model]
    thr = cfg.get("mic_threshold_db") or {}
    print(f"engine {eng}, model {mid}, voice detection {a.vad}", flush=True)
    for spk in a.speakers or tqconfig.speakers(cfg):
        x = load_pcm(os.path.join(W, spk + ".wav")); db = frame_db(x)
        if a.vad == "own":
            x, frac = speech_only(x, thr.get(spk)); print(f"{spk}: speech {frac * 100:.0f}% of the file", flush=True)
        segs, dt = transcribe(eng, mid, x, a.vad)
        redo = []
        if not a.no_redo:
            t1 = time.time(); segs, redo = redo_holes(eng, mid, x, segs, db, thr.get(spk)); dt += time.time() - t1
            for h0, h1, o, n, used in redo:
                print(f"{spk}: dropped window {h0:.1f}-{h1:.1f} s: {o} -> {n} words{'' if used else ' (kept the first pass)'}", flush=True)
        dst = os.path.join(W, out_name(a, spk)); os.makedirs(os.path.dirname(dst), exist_ok=True)
        json.dump({"source": spk + ".wav", "model": mid, "engine": eng, "vad": a.vad, "prompt": PROMPT, "segments": segs, "seconds": round(dt, 1),
                   "redo": [{"start": round(h0, 2), "end": round(h1, 2), "words_before": o, "words_after": n, "used": u} for h0, h1, o, n, u in redo]},
                  open(dst, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{spk}: {sum(len(s['words']) for s in segs)} words in {dt:.0f} s -> {dst}", flush=True)


if __name__ == "__main__":
    main()
