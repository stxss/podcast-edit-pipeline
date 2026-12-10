# Whole-program cut check: render the edited audio exactly as the EDL places it (picture segments + each mic's gated
# audio clips), transcribe it, and diff the words heard against the words that should survive.
# Every difference is mapped back to the nearest join; differences right at a join are the cut problems:
#   missing  a kept word next to a join is not heard -> the cut clipped it
#   extra    a word next to a join is heard that should be gone -> leaked syllable / surviving filler
# Incremental: the render is split into chunks of <= 29 s at quiet frames chosen by SOURCE time (one near every 20 s of
# the recording, never within 0.5 s of a join), so a chunk's audio depends only on the cuts inside it. Each chunk's
# words are cached by its audio bytes (<work>/check/asr_cache.json); a rebuild after a review re-transcribes only the
# chunks whose cuts changed, all of them in one batched Whisper call. (Per-cut 4 s clips made Whisper hallucinate;
# 20-29 s chunks that start and end in a pause read like the original.)
# Run with the GPU Python:   <gpu_python from local.json> tq/check_render.py episodes/EPxx.json [--model NAME]
# Writes <work>/check_render.json {joins, flagged_joins, ...} and <work>/check/render.wav (16 kHz, the edit as heard).
import json, os, re, sys, time, wave, difflib, argparse, hashlib, bisect
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tqconfig, verbatim as VB
from audio import SR, load_pcm, mix_gain

FPS = 30; NEAR = 0.6     # a difference within NEAR s (output time) of a join belongs to that join
GRID, WIN, EDGE, MAXLEN = 20.0, 4.0, 0.5, 29.0   # chunk anchors every GRID s of source, searched +-WIN s, EDGE s off joins
FILL = {"um", "uh", "umm", "uhm", "uhh", "er", "erm", "hmm", "mm", "ah"}
PROMPT = "Um, uh, so, like, you know, I- I mean, uh, we- we were, um, yeah."


def norm(t):   # filler tags as words, numbers as spoken ("2026" = "twenty twenty six": transcripts write them differently)
    import align as AL
    t = re.sub(r"\[(um|uh|hmm|mm|ah|er)\]", r" \1 ", t.lower())
    if re.search(r"\d,\d", t): t = t.replace(",", "")
    t = re.sub(r"(\d+)(st|nd|rd|th|s)?", AL.say_number, t)
    return [x for x in re.sub(r"[^a-z' ]", " ", t).split() if x]


def chunk_plan(segs, quiet):
    """Chunks of the output as lists of source sample ranges. quiet(lo, hi) -> source sample of the quietest usable
    10 ms frame in [lo, hi) s of source, or None. Boundaries depend only on the source audio and the cuts near them."""
    smp = lambda f: int(f / FPS * SR)
    bounds = []                               # source samples where a new chunk starts (inside a kept segment)
    g = GRID
    while g < segs[-1][1] / FPS:
        q = quiet(g - WIN, g + WIN)
        if q is not None and (not bounds or q > bounds[-1]): bounds.append(q)
        g += GRID
    def pieces(lo, hi):                       # kept source ranges between two source samples
        return [(max(lo, smp(fa)), min(hi, smp(fb))) for fa, fb in segs if smp(fb) > lo and smp(fa) < hi]
    edges = [smp(segs[0][0])] + bounds + [smp(segs[-1][1])]
    out = []
    def add(lo, hi):
        ps = pieces(lo, hi)
        if sum(b - a for a, b in ps) <= MAXLEN * SR or len(ps) == 0: out.append(ps); return
        span = hi - lo; q = quiet((lo + span / 3) / SR, (lo + 2 * span / 3) / SR)
        if q is None:                         # no pause far enough from a join: split at the join nearest the middle
            q = min((a for a, b in ps[1:]), key=lambda a: abs(a - (lo + span / 2)), default=None)
        if q is None or not lo < q < hi:      # one segment longer than MAXLEN with no pause: split in the middle
            q = lo + (sum(b - a for a, b in ps) // 2 if len(ps) == 1 else span // 2)
        add(lo, q); add(q, hi)
    for lo, hi in zip(edges, edges[1:]): add(lo, hi)
    return [ps for ps in out if ps]


def load_model(model):
    """The faster-whisper model ("mlx" on Apple Silicon, where AW.transcribe loads its own)."""
    import asr_whisper as AW
    return "mlx" if AW.pick_engine("auto") == "mlx" else AW.faster_model(model)


def transcribe_chunks(fw, audios):
    """Words [[start, end, text], ...] (seconds into the chunk) for each chunk; one batched call on faster-whisper."""
    import asr_whisper as AW
    AW.PROMPT = PROMPT
    if fw == "mlx":
        return [[[w["start"], w["end"], w["word"]] for s in AW.transcribe("mlx", AW.MODELS["mlx"]["turbo"], x, "none")[0] for w in s["words"]] for x in audios]
    from faster_whisper import BatchedInferencePipeline
    pipe = BatchedInferencePipeline(model=fw)
    def clips_words(clips):     # clips: [(chunk, start s, end s)] -> words per clip, in chunk seconds
        parts = [audios[k][int(a * SR):int(b * SR)] for k, a, b in clips]
        st = np.cumsum([0] + [len(x) for x in parts]) / SR
        it, _ = pipe.transcribe(np.concatenate(parts), language="en", batch_size=16, word_timestamps=True, initial_prompt=PROMPT,
                                condition_on_previous_text=False, vad_filter=False, without_timestamps=False,
                                clip_timestamps=[{"start": float(a), "end": float(b)} for a, b in zip(st, st[1:])])
        got = [[] for _ in clips]   # (timestamp tokens on: with them off it skipped whole sentences)
        for s in it:
            for w in s.words or []:
                i = min(len(clips) - 1, max(0, bisect.bisect_right(st, (w.start + w.end) / 2) - 1))
                got[i].append([round(w.start - st[i] + clips[i][1], 3), round(w.end - st[i] + clips[i][1], 3), w.word.strip()])
        return got
    def holes(x, ws):           # >= 1 s without words that holds >= 0.3 s of speech (10 ms frames above -40 dB)
        k = len(x) // 160; loud = (x[:k * 160].reshape(k, 160) ** 2).mean(1) > 1e-4
        edges = [0.0] + [t for w in ws for t in (w[0], w[1])] + [len(x) / SR]
        return [(max(0.0, a - 0.2), min(len(x) / SR, b + 0.2)) for a, b in zip(edges[0::2], edges[1::2])
                if b - a >= 1.0 and loud[int(a * 100):int(b * 100)].sum() >= 30]
    out = clips_words([(k, 0.0, len(x) / SR) for k, x in enumerate(audios)])
    tried = set()
    for _ in range(3):          # batched decoding reads each clip once and can skip speech: read the skipped parts again
        clips = [(k, a, b) for k, ws in enumerate(out) for a, b in holes(audios[k], ws) if (k, a, b) not in tried]
        if not clips: break
        tried |= set(clips)
        for (k, a, b), ws in zip(clips, clips_words(clips)):
            new = [w for w in ws if a <= (w[0] + w[1]) / 2 < b and not any(o[0] < w[1] and o[1] > w[0] for o in out[k])]
            out[k] = sorted(out[k] + new)
    return out


def render_chunks(cfg, E, model, pcm):
    """The edit as heard, in chunks: [{o: output start s, pcm: int16, key}], the segments' output frames, the mic gates.
    pcm: {speaker: 16 kHz float audio in the reference clock}."""
    gain = {k: mix_gain(v) for k, v in pcm.items()}
    segs = E["segments"]; out_len = sum(b - a for a, b in segs)
    seg_out = []; pos = 0
    for fa, fb in segs: seg_out.append((fa, fb, pos)); pos += fb - fa
    seg_smp = [int(fa / FPS * SR) for fa, _, _ in seg_out]
    n_src = int(segs[-1][1] / FPS * SR) + SR
    mic_on = {}
    for spk in tqconfig.speakers(cfg):
        on = np.zeros(n_src, bool)
        for xa, ya in E["audio"][spk]: on[int(xa / FPS * SR):int(ya / FPS * SR)] = True
        mic_on[spk] = on
    def gated(i, j):   # the mics as heard (gated, levelled) over source samples [i, j)
        return sum(pcm[s][i:j] * mic_on[s][i:j] * gain[s] for s in pcm)
    # quietness of the heard mix per 10 ms of source (50 ms smoothed), usable only inside a segment, EDGE s off its ends
    nf = n_src // 160; x = np.zeros(nf * 160, np.float32)
    usable = np.zeros(nf, bool); e = int(EDGE * 100)
    for fa, fb in segs:
        i, j = int(fa / FPS * SR), int(fb / FPS * SR); g = gated(i, j); x[i:i + len(g)] = g[:max(0, len(x) - i)]
        usable[i // 160 + e:j // 160 - e] = True
    db = np.convolve(10 * np.log10((x.reshape(nf, 160) ** 2).mean(1) + 1e-10), np.ones(5) / 5, "same")
    def quiet(lo, hi):
        a_, b_ = max(0, int(lo * 100)), min(nf, int(hi * 100))
        if b_ <= a_ or not usable[a_:b_].any(): return None
        k = a_ + int(np.argmin(np.where(usable[a_:b_], db[a_:b_], np.inf))); return k * 160 + 80
    # chunks: their audio (pieces back to back, 10 ms ramps at each segment edge) and where they start in the output
    f10 = int(0.01 * SR); ramp = np.linspace(0, 1, f10, dtype=np.float32)
    seg_s = {int(fa / FPS * SR): fa for fa, _ in segs}; seg_e = {int(fb / FPS * SR) for _, fb in segs}
    chunks = []
    for ps in chunk_plan(segs, quiet):
        parts = []
        for i, j in ps:
            p = x[i:j].copy()   # the gated mix computed above (same samples: every piece lies inside one segment)
            if i in seg_s and len(p) > 2 * f10: p[:f10] *= ramp
            if j in seg_e and len(p) > 2 * f10: p[-f10:] *= ramp[::-1]
            parts.append(p)
        audio = (np.clip(np.concatenate(parts), -1, 1) * 32767).astype(np.int16)
        i0 = ps[0][0]; k = max(0, bisect.bisect_right(seg_smp, i0) - 1)
        o0 = seg_out[k][2] / FPS + (i0 / SR - seg_out[k][0] / FPS)
        chunks.append({"o": o0, "pcm": audio, "key": hashlib.sha1(audio.tobytes() + (model + PROMPT).encode()).hexdigest()})
    return chunks, seg_out, mic_on


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--model", default="mobiuslabsgmbh/faster-whisper-large-v3-turbo")
    ap.add_argument("--no-cache", action="store_true", help="transcribe every chunk again")
    ap.add_argument("--warm", action="store_true", help="(run_post) load the model now, start when stdin says go")
    a = ap.parse_args(); t0 = time.time()
    cfg = tqconfig.load(a.config); W = cfg["work"]
    M = {"pcm": {s: load_pcm(os.path.join(W, s + ".wav"), tqconfig.shift_s(cfg, s)) for s in tqconfig.speakers(cfg)}}
    gpu = tqconfig.warm(lambda: M.update(fw=load_model(a.model)))
    if a.warm: t0 = time.time()
    E = json.load(open(os.path.join(W, "edl.json")))
    chunks, seg_out, mic_on = render_chunks(cfg, E, a.model, M["pcm"])
    segs = E["segments"]; out_len = sum(b - a for a, b in segs); starts = [fa for fa, _, _ in seg_out]
    def to_out(f):     # source frame -> output frame (None if cut)
        k = bisect.bisect_right(starts, f) - 1
        if k >= 0 and f < seg_out[k][1]: return seg_out[k][2] + (f - seg_out[k][0])
        return None
    os.makedirs(os.path.join(W, "check"), exist_ok=True)
    wp = os.path.join(W, "check", "render.wav"); ww = wave.open(wp, "wb"); ww.setnchannels(1); ww.setsampwidth(2); ww.setframerate(SR)
    ww.writeframes(b"".join(c["pcm"].tobytes() for c in chunks)); ww.close()
    t_render = time.time() - t0
    # transcribe the chunks not in the cache
    cp = os.path.join(W, "check", "asr_cache.json")
    try: cache = {} if a.no_cache else json.load(open(cp, encoding="utf-8"))
    except Exception: cache = {}
    todo = [c for c in chunks if c["key"] not in cache]
    if todo:
        for c, ws in zip(todo, gpu(lambda: transcribe_chunks(M["fw"], [c["pcm"].astype(np.float32) / 32768 for c in todo]))): cache[c["key"]] = ws
    now = time.time(); used = {c["key"] for c in chunks}
    for c in chunks: cache[c["key"]] = cache[c["key"]]
    meta = cache.pop("_used", {}); meta.update({k: now for k in used})
    keep = sorted((k for k in cache if k in meta), key=lambda k: -meta[k])[:max(400, 4 * len(used))]   # older revisions stay a while
    cache = {k: cache[k] for k in keep}; cache["_used"] = {k: meta[k] for k in keep}
    tmp = cp + ".tmp"; open(tmp, "w", encoding="utf-8").write(json.dumps(cache)); os.replace(tmp, cp)
    heard = [{"t": t, "o": c["o"] + (s + e_) / 2} for c in chunks for s, e_, w in cache[c["key"]] for t in norm(w)]
    t_asr = time.time() - t0 - t_render
    # intended words: source words whose middle is kept AND whose mic is open there, in output order
    intended = []
    for w in sum((VB.load(cfg, s) for s in tqconfig.speakers(cfg)), []):
        m = (w["s"] + w["e"]) / 2; o = to_out(int(m * FPS))
        if o is None or not mic_on[w["spk"]][min(len(mic_on[w["spk"]]) - 1, int(m * SR))]: continue
        for t in norm(w["raw"]): intended.append({"t": t, "o": o / FPS + (m * FPS - int(m * FPS)) / FPS, "src": round(m, 2), "spk": w["spk"]})
    intended.sort(key=lambda x: x["o"])
    # joins in output seconds, with the source gap they skip
    joins = [{"o": p / FPS, "src_gap": [round(seg_out[k - 1][1] / FPS, 3), round(fa / FPS, 3)]} for k, (fa, fb, p) in enumerate(seg_out) if k]
    jo = np.array([j["o"] for j in joins])
    for j in joins: j.update(missing=[], extra=[], filler_left=[])
    A = [x for x in intended if x["t"] not in FILL]; B = [x for x in heard if x["t"] not in FILL]
    sm = difflib.SequenceMatcher(None, [x["t"] for x in A], [x["t"] for x in B], autojunk=False)
    far = 0
    def near(o):
        k = int(np.argmin(np.abs(jo - o))) if len(jo) else -1
        return k if k >= 0 and abs(jo[k] - o) <= NEAR else None
    def same(xs, ys):   # spelling / contraction differences between two transcripts are not cut problems
        p, q = "".join(x["t"] for x in xs).replace("'", ""), "".join(y["t"] for y in ys).replace("'", "")
        p, q = p.replace("are", "re").replace("is", "s").replace("not", "nt").replace("will", "ll"), q.replace("are", "re").replace("is", "s").replace("not", "nt").replace("will", "ll")
        return bool(p) and bool(q) and difflib.SequenceMatcher(None, p, q).ratio() >= 0.7
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal": continue
        if op == "replace" and same(A[i1:i2], B[j1:j2]): continue
        for x in A[i1:i2]:
            k = near(x["o"]); (joins[k]["missing"].append(x["t"]) if k is not None else None); far += k is None
        for x in B[j1:j2]:
            k = near(x["o"]); (joins[k]["extra"].append(x["t"]) if k is not None else None); far += k is None
    # fillers heard right at a join where a filler was meant to be cut
    for x in heard:
        if x["t"] in FILL:
            k = near(x["o"])
            if k is not None and abs(jo[k] - x["o"]) < 0.35: joins[k]["filler_left"].append(x["t"])
    # a join only counts when the words differ (a missing word that is also heard as extra = same word, timing noise)
    bad = []
    for j in joins:
        miss, ext = list(j["missing"]), list(j["extra"])
        for t in list(miss):
            if t in ext: miss.remove(t); ext.remove(t)
        j["missing"], j["extra"] = miss, ext
        if miss or ext or j["filler_left"]: bad.append(j)
    res = {"model": a.model, "joins": len(joins), "flagged": len(bad), "diffs_away_from_joins": far,
           "match_ratio": round(sm.ratio(), 3), "seconds": round(time.time() - t0, 1), "asr_seconds": round(t_asr, 1),
           "chunks": len(chunks), "chunks_transcribed": len(todo), "flagged_joins": bad}
    json.dump(res, open(os.path.join(W, "check_render.json"), "w", encoding="utf-8"), indent=1)
    print(f"render {out_len / FPS / 60:.1f} min, {len(joins)} joins, {len(bad)} flagged, {far} differences away from joins, "
          f"word match {sm.ratio():.3f}, {len(todo)}/{len(chunks)} chunks transcribed, {time.time() - t0:.0f} s")
    for j in bad[:25]:
        s = j["src_gap"]; print(f"  join at {int(j['o'] // 60)}:{j['o'] % 60:05.2f} (source {s[0]:.2f}-{s[1]:.2f}) missing {j['missing']} extra {j['extra']} filler {j['filler_left']}")

if __name__ == "__main__": main(); tqconfig.warm_exit()
