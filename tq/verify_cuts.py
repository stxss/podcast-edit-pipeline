# Checks every cut against the audio itself.
# For each cut: take the words just before and after it (aligned transcript), and force-align them (MMS_FA, GPU)
# to the original audio and to the edited audio (cut removed, 10 ms crossfade, both mics mixed).
# A kept word that the cut clipped or removed loses most of its alignment score; untouched words keep it.
# (Re-transcribing with Whisper was tried first: on 4 s clips it loops/hallucinates and flagged good cuts.)
# Run with the GPU Python (gpu_python in local.json): <gpu_python> tq/verify_cuts.py episodes/EPxx.json
# Writes <work>/verify.json: {item_id: {status: pass|fail|unclear, reason, words:[[word, score_before, score_after]]}}
# A cut's result depends only on its edges, its kind and the episode's audio + transcripts, so results are cached in
# <work>/check/verify_cache.json: a rebuild after a review aligns only the cuts that are new (no model load if none).
import json, os, re, sys, time, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tqconfig
import verbatim as VB
import truth as TR
from audio import SR, load_pcm, mix_gain

FPS = 30; CTX = 1.2          # seconds of kept speech checked on each side of a cut
DROP = 0.35                               # kept word fails if score_after < DROP * score_before
TAG = re.compile(r"\[(UM|UH|HMM|MM|AH|ER)\]", re.I)

cut_id = TR.cut_id

def letters(raw):
    if TAG.fullmatch(raw.strip()): return "um" if "UM" in raw.upper() else "uh"
    t = re.sub(r"\d", lambda m: " " + "zero one two three four five six seven eight nine".split()[int(m.group(0))] + " ", raw.lower())
    return re.sub(r"[^a-z]", "", t)

def main():
    cfg = tqconfig.load(sys.argv[1]); W = cfg["work"]; t0 = time.time()
    # cache: valid while the audio, transcripts, sync and this file are unchanged
    files = [os.path.join(W, s + ".wav") for s in tqconfig.speakers(cfg)] + [
        os.path.join(W, (cfg.get("transcripts_verbatim") or cfg["transcripts"])[s]) for s in tqconfig.speakers(cfg)] + [os.path.abspath(__file__)]
    fp = hashlib.sha1(json.dumps([[os.path.getsize(f), os.path.getmtime(f)] for f in files] + [cfg["_shift"]], sort_keys=True).encode()).hexdigest()
    cp = os.path.join(W, "check", "verify_cache.json")
    try: cache = json.load(open(cp, encoding="utf-8")); cache = cache["items"] if cache.get("fp") == fp else {}
    except Exception: cache = {}
    S = {}
    def mixed():
        pcm = {s: load_pcm(os.path.join(W, s + ".wav"), tqconfig.shift_s(cfg, s)) for s in tqconfig.speakers(cfg)}
        S["n"] = n = min(len(v) for v in pcm.values())
        S["mix"] = sum(v[:n] * mix_gain(v) for v in pcm.values())
    def setup():     # the aligner and the mixed audio: only needed when a cut is not in the cache
        import threading
        th = threading.Thread(target=mixed); th.start()          # the wavs load while torch imports (3 s)
        import torch
        from torchaudio.pipelines import MMS_FA as bundle
        S["dev"] = dev = "cuda" if torch.cuda.is_available() else "cpu"; S["torch"] = torch
        S["model"] = bundle.get_model(with_star=False).to(dev); S["tok"] = bundle.get_tokenizer(); S["aligner"] = bundle.get_aligner()
        with torch.inference_mode(): S["model"](torch.zeros(1, SR, device=dev))   # first CUDA call (0.2 s) here, not in the first cut
        th.join()
    words = sorted(sum((VB.load(cfg, s) for s in tqconfig.speakers(cfg)), []), key=lambda w: w["s"])
    gpu = tqconfig.warm(setup); t0 = time.time()
    E = json.load(open(os.path.join(W, "edl.json"))); kept = TR.union([[a / FPS, b / FPS] for a, b in E["segments"]])
    D = json.load(open(os.path.join(W, "detections.json")))
    manual = [(a, b) for a, b, _, why in E["cuts"] if why.startswith("manual:")]
    items = []
    for a, b, spk, why in E["cuts"]:
        if TR.overlap(a, b, kept) > 0.5 * (b - a): continue
        if not why.startswith("manual:") and any(x - 0.05 <= a and b <= y + 0.05 for x, y in manual): continue
        items.append((cut_id("edl:" + why.split(":")[0], spk, a, b), a, b))
    for a, b, spk, kind, txt, conf in D["cuts"]:
        items.append((cut_id("det:" + kind, spk, a, b), a, b))

    def scores(audio, ws):
        """mean alignment score per word (list of letter strings) on this audio."""
        torch = S["torch"]; x = torch.from_numpy(np.clip(audio, -1, 1)).unsqueeze(0).to(S["dev"])
        with torch.inference_mode():
            em, _ = S["model"](x)
        spans = S["aligner"](em[0], S["tok"](ws))
        return [float(np.mean([s.score for s in sp])) for sp in spans]

    out = {}
    INTENDED = ("edl:manual", "edl:repeat", "edl:restart", "det:fragment")   # these cuts are meant to remove real words
    FILL = {"um", "uh"}
    def check(iid, a, b):
        # hard rule first: never cut through a word, never remove a real word unless the cut is meant to
        part = [w for w in words if w["e"] - w["s"] >= 0.05 and w["s"] < b - 0.03 and w["e"] > a + 0.03 and not (w["s"] >= a - 0.02 and w["e"] <= b + 0.02)]
        # words squeezed to < 50 ms by the aligner count as a point at their start
        full = [w for w in words if w["s"] >= a - 0.02 and (w["e"] <= b + 0.02 if w["e"] - w["s"] >= 0.05 else w["s"] < b - 0.02)
                and letters(w["raw"]) not in FILL and letters(w["raw"])]
        if part:
            return {"status": "fail", "reason": "cuts through: " + " ".join(w["raw"] for w in part[:4]), "words": []}
        if full and not iid.startswith(INTENDED):
            return {"status": "fail", "reason": "removes real word(s): " + " ".join(w["raw"] for w in full[:4]), "words": []}
        left = [w for w in words if a - CTX <= w["s"] and w["e"] <= a + 0.03 and letters(w["raw"])]
        right = [w for w in words if b - 0.03 <= w["s"] and w["e"] <= b + CTX and letters(w["raw"])]
        inside = [w for w in words if w["s"] > a - 0.03 and w["e"] < b + 0.03 and letters(w["raw"])]
        if not left and not right:
            return {"status": "unclear", "reason": "no words next to the cut", "words": []}
        gpu()
        n, mix = S["n"], S["mix"]
        lo = min([w["s"] for w in left] + [a]) - 0.3; hi = max([w["e"] for w in right] + [b]) + 0.3
        i0, i1 = max(0, int(lo * SR)), min(n, int(hi * SR)); xa, xb = int(a * SR) - i0, int(b * SR) - i0
        before = mix[i0:i1].copy()
        if b - a > 20:   # long editorial cut: align only the edges of the removed part
            inside = [w for w in inside if w["s"] < a + 1.5 or w["e"] > b - 1.5]
            before = np.concatenate([before[:xa + int(1.5 * SR)], before[xb - int(1.5 * SR):]]); xb = xa + int(3.0 * SR)
        f = int(0.01 * SR); L, R = before[:xa].copy(), before[xb:].copy()
        if len(L) > f and len(R) > f:
            ramp = np.linspace(0, 1, f, dtype=np.float32); L[-f:] = L[-f:] * (1 - ramp) + R[:f] * ramp; R = R[f:]
        after = np.concatenate([L, R])
        kw = left + right
        try:
            sb = gpu(scores, before, [letters(w["raw"]) for w in left + inside + right])
            sa = gpu(scores, after, [letters(w["raw"]) for w in kw])
        except Exception as ex:
            return {"status": "unclear", "reason": f"aligner: {ex}"[:80], "words": []}
        sb_kept = sb[:len(left)] + sb[len(left) + len(inside):]
        rows = [[w["raw"], round(x, 3), round(y, 3)] for w, x, y in zip(kw, sb_kept, sa)]
        lost = [r[0] for r in rows if r[1] >= 0.15 and r[2] < DROP * r[1]]
        edge_ids = ({id(left[-1])} if left else set()) | ({id(right[0])} if right else set())
        weak = [r[0] for r, w in zip(rows, kw) if id(w) in edge_ids and r[1] >= 0.15 and r[2] < 0.6 * r[1] and r[0] not in lost]
        if lost: st, why = "fail", "kept word(s) damaged: " + " ".join(lost[:5])
        elif weak: st, why = "fail", "word at the cut sounds clipped: " + " ".join(weak)
        else: st, why = "pass", ""
        return {"status": st, "reason": why, "words": rows}

    new = 0
    for iid, a, b in items:
        key = f"{iid}|{a!r}|{b!r}"
        if key in cache: out[iid] = cache[key]; continue
        new += 1; out[iid] = check(iid, a, b); cache[key] = out[iid]
    os.makedirs(os.path.dirname(cp), exist_ok=True); used = {f"{i}|{a!r}|{b!r}" for i, a, b in items}
    tmp = cp + ".tmp"; json.dump({"fp": fp, "items": cache if len(cache) <= 4 * len(used) + 500 else {k: v for k, v in cache.items() if k in used}}, open(tmp, "w", encoding="utf-8")); os.replace(tmp, cp)
    json.dump(out, open(os.path.join(W, "verify.json"), "w", encoding="utf-8"), indent=0, ensure_ascii=False)
    from collections import Counter
    print(f"verified {len(out)} cuts ({new} new, the rest cached) in {time.time() - t0:.0f} s:", dict(Counter(v["status"] for v in out.values())))

if __name__ == "__main__": main(); tqconfig.warm_exit()
