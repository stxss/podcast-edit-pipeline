# Synthetic episodes for fuzzing: two speakers, random turns, pauses, fillers, repeats, overlaps, a random clock shift,
# random manual cuts and review edits. Audio is noise bursts where the "words" are (the pipeline only needs levels and a
# voiced/unvoiced texture), so a whole episode builds in milliseconds and needs no real media.
#   make(seed, dir) -> (episode config path, show path, work dir)
import json, os, random, wave
import numpy as np

SR = 16000
WORDS = "so the thing about this is that we really need to think about how it works when you ship code to people".split()
FILL = ["um", "uh"]


def make(seed, root, minutes=None):
    rng = random.Random(seed); nprng = np.random.default_rng(seed)
    spk = ["host", "guest"]
    dur = (minutes or rng.choice([1.0, 1.5, 2.5])) * 60
    shift = {"host": 0.0, "guest": rng.choice([0.0, 0.0, -0.503, 0.067, 0.31, -1.2])}
    words = {s: [] for s in spk}; t = rng.uniform(1.0, 4.0)
    cur = rng.choice(spk); solo_until = 0
    while t < dur - 3:
        if t > solo_until:
            cur = rng.choice(spk)
            if rng.random() < 0.15: solo_until = t + rng.uniform(20, 70)      # one speaker holds the floor -> solo layout
        n = rng.randint(1, 14)
        for _ in range(n):
            r = rng.random()
            w = rng.choice(FILL) if r < 0.08 else rng.choice(WORDS)
            d = rng.uniform(0.08, 0.45) if w not in FILL else rng.uniform(0.2, 0.9)
            words[cur].append([w, t, t + d])
            if r > 0.93: words[cur].append([w, t + d + 0.05, t + 2 * d + 0.05]); t += d + 0.05   # said twice
            t += d + rng.choice([0.0, 0.02, 0.05, 0.1, 0.3])
        if rng.random() < 0.2:                                                  # the other one talks over the end / backchannel
            o = spk[1 - spk.index(cur)]; words[o].append([rng.choice(["yeah", "right", "mhm"]), max(0.5, t - 0.3), t + 0.2])
        t += rng.choice([0.1, 0.3, 0.7, 1.2, 2.5, 4.0])
    work = os.path.join(root, "work"); os.makedirs(work, exist_ok=True); os.makedirs(os.path.join(root, "episodes"), exist_ok=True)
    N = int(dur * SR)
    for s in spk:
        x = nprng.normal(0, 8.0, N + SR * 3).astype(np.float32)               # mic floor around -72 dB
        tr = []
        for w, a, b in sorted(words[s], key=lambda q: q[1]):
            la, lb = a - shift[s], b - shift[s]                                 # this speaker's own clock
            if la < 0.2 or lb > dur: continue
            i, j = int(la * SR), int(lb * SR); k = np.arange(j - i)
            amp = rng.uniform(2500, 9000)
            tone = np.sin(2 * np.pi * rng.uniform(95, 180) * k / SR) if w in FILL else nprng.normal(0, 0.5, j - i)
            x[i:j] += (amp * tone * np.hanning(j - i) ** 0.3).astype(np.float32)
            tr.append({"word": " " + w, "start": round(la + rng.uniform(-0.02, 0.02), 3), "end": round(lb + rng.uniform(-0.02, 0.02), 3)})
        wv = wave.open(os.path.join(work, s + ".wav"), "wb"); wv.setnchannels(1); wv.setsampwidth(2); wv.setframerate(SR)
        wv.writeframes(np.clip(x[:N], -32767, 32767).astype(np.int16).tobytes()); wv.close()
        segs = [tr[i:i + 12] for i in range(0, len(tr), 12)]
        json.dump({"segments": [{"start": g[0]["start"], "end": g[-1]["end"], "words": g} for g in segs if g]},
                  open(os.path.join(work, s + "_tr.json"), "w"))
    show = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "show", "show.json"), encoding="utf-8"))
    show["cut"]["solo_min_s"] = rng.choice([8.0, 15.0, 110.0]); show["premiere"]["intro_len"] = rng.choice([0, 300])
    if show["premiere"]["intro_len"] == 0: show["premiere"]["intro"] = None
    r2 = random.Random(seed * 7919 + 1)   # own stream, so the episodes of earlier seeds stay what they were
    if r2.random() < 0.5:                 # intro / outro as loose clips (recipe) instead of nests
        mk = lambda item, tr, at, n: {"item": item, "track": tr, "at": at, "in": 0, "out": n, "fades": [{"edge": "start", "frames": 10, "name": "Cross Dissolve"}]}
        if show["premiere"]["intro"]: show["premiere"]["intro"]["loose"] = {"offset": -r2.randint(0, 20), "clips": [mk("Intro.mov", "V13", -r2.randint(0, 120), 300), mk("Intro music.wav", "A4", -r2.randint(0, 140), 400)]}
        show["premiere"]["outro"] = {"loose": {"clips": [mk("Outro.mov", "V13", -r2.randint(0, 30), 300), mk("Outro music.wav", "A4", -r2.randint(0, 30), 280)]}}
    start, end = rng.uniform(2, 6), dur - rng.uniform(1, 4)
    mc = []
    for _ in range(rng.randint(0, 3)):
        a = rng.uniform(start + 2, end - 12); mc.append([round(a, 2), round(a + rng.uniform(0.5, 8), 2), "fuzz"])
    co_a = int(rng.uniform(start + 5, end - 20) * 30); co = [[co_a, co_a + rng.randint(170, 300)]]   # make_plan refuses a cold open shorter than the intro anchor (by design)
    cfg = {"episode": "FUZZ", "work": work.replace("\\", "/"), "raw": {s: (work + "/" + s + ".mov").replace("\\", "/") for s in spk},   # absolute: tests must not need local.json
           "transcripts": {s: s + "_tr.json" for s in spk},
           "sync": {"shift_s": shift, "offsets_frames": {"hostV": rng.randint(-8, 8), "guestV": rng.randint(-20, 20), "hostA": 0, "guestA": int(round(-shift["guest"] * 30))}},
           "show": {"start": round(start, 2), "end": round(end, 2)}, "mic_threshold_db": {"host": -55.0, "guest": -55.0},
           "manual_cuts": mc, "cold_open_frames": co,
           "chapters": [[round(start, 2), "One"], [round((start + end) / 2, 2), "Two"]],
           "shorts": [[round(start + 3, 2), round(min(end - 1, start + 25), 2), "SHORT: fuzz"]],
           "premiere": {"sequence": "FUZZ", "items": {"hostV": "F Host VIDEO", "hostA": "F Host AUDIO", "guestV": "F Guest VIDEO", "guestA": "F Guest AUDIO"}}}
    if rng.random() < 0.5:   # review panel edits: pinned hand cuts and a hand-drawn mute, on frames
        a = round(rng.uniform(start + 3, end - 8) * 30) / 30
        json.dump({"decisions": {}, "user_cuts": [{"a": a, "b": a + rng.randint(4, 60) / 30, "spk": "host", "kind": "cut", "decision": "cut", "fade": rng.choice([None, 4])},
                                                    {"a": a + 3, "b": a + 3.5, "spk": "guest", "kind": "mute", "decision": "mute"}]}, open(os.path.join(work, "review.json"), "w"))
    cp = os.path.join(root, "episodes", "FUZZ.json"); json.dump(cfg, open(cp, "w"), indent=1)
    sp = os.path.join(root, "show.json"); json.dump(show, open(sp, "w"), indent=1)
    return cp, sp, work
