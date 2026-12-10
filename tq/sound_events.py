#!/usr/bin/env python3
"""What is that sound? A sound-event layer under the whole pipeline: laughs, coughs, breaths, mouth noises, clicks, clipping.

    python tq/sound_events.py <EP>            # writes <work>/sound_events.npz + sound_events.json (cached: source audio never changes)
    python tq/sound_events.py <EP> --at theo 2879.8 2880.7     # what is on that mic there

Three detectors, one timeline per speaker (the speaker's own mic; <id>.wav is in that speaker's clock, everything stored here
is in the reference clock: + sync.shift_s):
  1. AST (MIT/ast-finetuned-audioset-10-10-0.4593, AudioSet's 527 classes, mAP 0.459) on 1 s windows every 0.25 s, on the GPU
     (~380 windows/s, about a minute for a 45-minute two-mic episode). Classes are pooled into the groups in GROUPS.
  2. Mouth clicks / lip smacks (DSP, <id>_48k.wav): a burst of high-frequency energy (> 2.5 kHz) shorter than 30 ms that stands
     well above the floor, outside speech-level sound. AST cannot see these (a 10 ms click in a 1 s window).
  3. Clipping (DSP, <id>_48k.wav): runs of >= 3 samples at digital full scale.

Who reads it: detect.py (a laugh / gasp / speech-like sound is never a mute or a pause cut; "cough/noise" pre-ticks only what
sounds like a cough / throat / sniff / click), build_edl.py (the mic gate keeps a laugh on the listener's mic), review.py
(every item says what it sounds like). `label(work, spk, a, b)` is the one query everyone uses.
"""
import os, sys, json, argparse, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
WIN, HOP_S = 1.0, 0.25
# AudioSet class name -> group. A group's score is the max over its classes.
GROUPS = {
    "laugh":  ["Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle", "Baby laughter"],
    "speech": ["Speech", "Male speech, man speaking", "Female speech, woman speaking", "Conversation", "Narration, monologue",
               "Whispering", "Humming", "Babbling"],
    "gasp":   ["Gasp", "Sigh", "Groan", "Grunt", "Snort", "Whimper"],
    "breath": ["Breathing", "Pant", "Wheeze", "Snoring"],
    "cough":  ["Cough", "Throat clearing", "Sneeze"],
    "sniff":  ["Sniff"],
    "mouth":  ["Chewing, mastication", "Biting", "Gargling", "Burping, eructation", "Hiccup", "Slap, smack"],
    "click":  ["Clicking", "Tick", "Tap", "Mouse", "Typing", "Computer keyboard", "Knock", "Thump, thud", "Clickety-clack"],
    "music":  ["Music", "Musical instrument"],
}
G = list(GROUPS)
# content: a listener hears it as part of the conversation (never muted / cut by default). noise: safe to remove.
# Measured on the editor's own timelines (EP06/08/09, tq/sound_eval.py, exact spans): of 74 wordless sounds our edit kept he
# kept 56 of 59 that AST hears as speech (words the transcript missed); gasp/sigh 4 of 5 kept, so gasp is a label only, not a rule.
# The mute rule that uses this: loud+short pre-tick 50% precision -> 75% when laughs / wordless speech are left alone, 0 lost.
CONTENT = ("laugh", "speech")
NOISE = ("cough", "sniff", "mouth", "click", "breath", "gasp")


def _wavs(work, s):
    return os.path.join(work, f"{s}.wav"), os.path.join(work, f"{s}_48k.wav")


def scan_ast(path, log=print):
    import torch, soundfile as sf
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    fe = ASTFeatureExtractor.from_pretrained(MODEL)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = ASTForAudioClassification.from_pretrained(MODEL, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    lab = {v: int(k) for k, v in m.config.id2label.items()}
    cols = [[lab[c] for c in GROUPS[g] if c in lab] for g in G]
    x, sr = sf.read(path, dtype="float32"); assert sr == 16000, path
    n = int((len(x) / sr - WIN) / HOP_S) + 1
    t = np.arange(n) * HOP_S + WIN / 2
    # skip windows that are near digital silence (nothing to classify): rms over the window < -55 dBFS
    hop = int(HOP_S * sr); fr = np.sqrt(np.add.reduceat(x[: (len(x) // hop) * hop] ** 2, np.arange(0, (len(x) // hop) * hop, hop)) / hop + 1e-12)
    win_db = 20 * np.log10(np.maximum.reduce([fr[np.minimum(np.arange(n) + k, len(fr) - 1)] for k in range(int(WIN / HOP_S))]))
    todo = np.flatnonzero(win_db > -55)
    P = np.zeros((n, len(G)), np.float16); top = np.full(n, -1, np.int16); topp = np.zeros(n, np.float16)
    B = 64; t0 = time.time()
    for k in range(0, len(todo), B):
        ids = todo[k:k + B]
        f = fe([x[int((t[i] - WIN / 2) * sr): int((t[i] + WIN / 2) * sr)] for i in ids], sampling_rate=sr, return_tensors="pt")["input_values"].to(dev)
        with torch.no_grad():
            p = torch.sigmoid(m(f.to(m.dtype)).logits.float()).cpu().numpy()
        P[ids] = np.stack([p[:, c].max(1) for c in cols], 1)
        top[ids] = p.argmax(1); topp[ids] = p.max(1)
    log(f"  AST {os.path.basename(path)}: {len(todo)}/{n} windows in {time.time() - t0:.1f}s")
    return t, P, top, topp, m.config.id2label


def scan_clicks(path48):
    """Mouth clicks / lip smacks: short (< 30 ms) high-frequency bursts well above the local HF floor, not inside loud speech."""
    import soundfile as sf
    x, sr = sf.read(path48, dtype="float32")
    # high-frequency emphasis: second difference (+12 dB/octave, ~0 below 1 kHz), no blocks so no seams
    hp = np.zeros_like(x); hp[2:] = x[2:] - 2 * x[1:-1] + x[:-2]
    h = int(0.002 * sr)                       # 2 ms hops
    n = len(x) // h
    e = 20 * np.log10(np.sqrt((hp[: n * h].reshape(n, h) ** 2).mean(1)) + 1e-9)
    full = 20 * np.log10(np.sqrt((x[: n * h].reshape(n, h) ** 2).mean(1)) + 1e-9)
    from numpy.lib.stride_tricks import sliding_window_view as sw
    k = 250                                   # 0.5 s median floor
    floor = np.median(sw(np.pad(e, (k // 2, k - k // 2 - 1), mode="edge"), k)[:, ::5], axis=1)
    # the mic's quiet floor (room tone between words): 10th percentile of the broadband level over 10 s
    q = np.percentile(sw(np.pad(full, (2500, 2499), mode="edge"), 5000)[::250], 10, axis=1)
    quiet = np.repeat(q, 250)[:n]
    hot = (e > floor + 18) & (e > -65)
    out = []; i = 0
    while i < n:
        if not hot[i]: i += 1; continue
        j = i
        while j < n and hot[j]: j += 1
        # a click is short, and the 80 ms on each side of it are near room tone (a consonant sits inside louder speech)
        ctx = np.r_[full[max(0, i - 40): max(0, i - 3)], full[j + 3: j + 40]]
        if (j - i) * 0.002 <= 0.03 and ctx.size and np.percentile(ctx, 80) < quiet[i] + 12:
            out.append([round(i * 0.002, 3), round(j * 0.002, 3), round(float(e[i:j].max() - floor[i]), 1)])
        i = j
    return out


def scan_clipping(path48):
    import soundfile as sf
    x, sr = sf.read(path48, dtype="int16")
    a = np.abs(x.astype(np.int32)) >= 32700
    out = []; i = 0; idx = np.flatnonzero(a)
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] - idx[j] <= 1: j += 1
        if j - i + 1 >= 3: out.append([round(idx[i] / sr, 3), round((idx[j] + 1) / sr, 3), int(j - i + 1)])
        i = j + 1
    merged = []
    for r in out:
        if merged and r[0] - merged[-1][1] < 0.05: merged[-1][1] = r[1]; merged[-1][2] += r[2]
        else: merged.append(r)
    return merged


def events(t, P, thr=0.25, groups=G):
    """Merge windows into events: [a, b, group, peak] where the group's score >= thr."""
    out = []
    for gi, g in enumerate(G):
        if g not in groups: continue
        on = P[:, gi].astype(np.float32) >= thr
        i = 0
        while i < len(on):
            if not on[i]: i += 1; continue
            j = i
            while j < len(on) and on[j]: j += 1
            out.append([round(float(t[i] - WIN / 2 + 0.25), 2), round(float(t[j - 1] + WIN / 2 - 0.25), 2), g, round(float(P[i:j, gi].max()), 3)])
            i = j
    return sorted(out)


def run(cfg, log=print):
    import tqconfig
    W = cfg["work"]; S = tqconfig.speakers(cfg); arr = {}; js = {"model": MODEL, "win": WIN, "hop": HOP_S, "groups": GROUPS, "speakers": {}}
    for s in S:
        p16, p48 = _wavs(W, s)
        t, P, top, topp, id2 = scan_ast(p16, log)
        sh = tqconfig.shift_s(cfg, s); t = t + sh          # the wavs are in the speaker's own clock: store reference time
        arr[f"{s}_t"] = t; arr[f"{s}_P"] = P; arr[f"{s}_top"] = top; arr[f"{s}_topp"] = topp
        t0 = time.time()
        clicks = [[round(a + sh, 3), round(b + sh, 3), d] for a, b, d in scan_clicks(p48)] if os.path.exists(p48) else []
        clip = [[round(a + sh, 3), round(b + sh, 3), n] for a, b, n in scan_clipping(p48)] if os.path.exists(p48) else []
        log(f"  {s}: {len(clicks)} mouth clicks, {len(clip)} clipped spots ({sum(c[2] for c in clip)} samples) in {time.time() - t0:.1f}s")
        js["speakers"][s] = {"events": events(t, P, groups=[g for g in G if g != "speech"]), "clicks": clicks, "clipping": clip}
    arr["labels"] = np.array([id2[i] for i in range(len(id2))])
    np.savez_compressed(os.path.join(W, "sound_events.npz"), **arr)
    json.dump(js, open(os.path.join(W, "sound_events.json"), "w"), indent=0)
    return js


_M = {}
def _model():
    if "m" not in _M:
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = ASTForAudioClassification.from_pretrained(MODEL, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
        lab = {v: int(k) for k, v in m.config.id2label.items()}
        _M.update(m=m, fe=ASTFeatureExtractor.from_pretrained(MODEL), dev=dev, id2=m.config.id2label,
                  cols=[[lab[c] for c in GROUPS[g] if c in lab] for g in G])
    return _M


def span_key(spk, a, b): return f"{spk}|{a:.3f}|{b:.3f}"


def classify_spans(cfg, spans, log=print):
    """Exact-span classification: AST hears only [a, b] of that mic (nothing around it), so a short sound next to words is
    judged on itself. spans = [(spk, a, b)] in reference time. Cached in <work>/sound_spans.json; returns {key: scores}."""
    import tqconfig, soundfile as sf
    W = cfg["work"]; p = os.path.join(W, "sound_spans.json")
    C = json.load(open(p)) if os.path.exists(p) else {}
    todo = [(s, a, b) for s, a, b in spans if span_key(s, a, b) not in C]
    if todo:
        import torch
        M = _model(); t0 = time.time(); X = {}
        for s in {x[0] for x in todo}:
            X[s] = sf.read(os.path.join(W, f"{s}.wav"), dtype="float32")[0]
        for k in range(0, len(todo), 64):
            ch = todo[k:k + 64]; segs = []
            for s, a, b in ch:
                sh = tqconfig.shift_s(cfg, s); i, j = int((a - sh) * 16000), int((b - sh) * 16000)
                seg = X[s][max(0, i): max(i + 1, j)]
                segs.append(seg if len(seg) >= 4000 else np.pad(seg, ((4000 - len(seg)) // 2, 4000 - len(seg) - (4000 - len(seg)) // 2)))
            f = M["fe"](segs, sampling_rate=16000, return_tensors="pt")["input_values"].to(M["dev"])
            with torch.no_grad():
                pr = torch.sigmoid(M["m"](f.to(M["m"].dtype)).logits.float()).cpu().numpy()
            for (s, a, b), q in zip(ch, pr):
                C[span_key(s, a, b)] = {**{g: round(float(q[c].max()), 3) for g, c in zip(G, M["cols"])}, "top": M["id2"][int(q.argmax())]}
        log(f"  sound_events: {len(todo)} spans classified in {time.time() - t0:.1f}s")
        json.dump(C, open(p, "w"), indent=0)
    return {span_key(s, a, b): C[span_key(s, a, b)] for s, a, b in spans}


_CACHE = {}
def _spans(work):
    p = os.path.join(work, "sound_spans.json")
    if not os.path.exists(p): return {}
    k = ("spans", p, os.path.getmtime(p))
    if k not in _CACHE: _CACHE[k] = json.load(open(p))
    return _CACHE[k]


def _load(work):
    p = os.path.join(work, "sound_events.npz")
    if not os.path.exists(p): return None
    k = (p, os.path.getmtime(p))
    if k not in _CACHE:
        z = np.load(p); [_CACHE.pop(x) for x in [x for x in _CACHE if x[0] == p]]; _CACHE[k] = {f: z[f] for f in z.files}
        jp = os.path.join(work, "sound_events.json")
        _CACHE[k]["_json"] = json.load(open(jp)) if os.path.exists(jp) else {}
    return _CACHE[k]


def label(work, spk, a, b):
    """{group: score} over [a, b] on spk's mic (max over windows mostly inside it), plus 'top' (AudioSet class) and 'clicks'.
    None when the episode has no sound_events.npz."""
    Z = _load(work)
    if Z is None or f"{spk}_t" not in Z: return None
    ex = _spans(work).get(span_key(spk, a, b))      # exact-span result (classify_spans) wins over the 1 s timeline
    if ex:
        cl = (Z["_json"].get("speakers", {}).get(spk, {}) or {}).get("clicks", [])
        return {**ex, "clicks": sum(1 for c in cl if a <= c[0] <= b), "exact": True}
    t, P = Z[f"{spk}_t"], Z[f"{spk}_P"].astype(np.float32)
    m = (t >= a - 0.25) & (t <= b + 0.25)       # windows whose centre is within a quarter second of the span
    if not m.any(): m = np.abs(t - (a + b) / 2) == np.abs(t - (a + b) / 2).min()
    sc = {g: round(float(P[m, i].max()), 3) for i, g in enumerate(G)}
    k = np.flatnonzero(m)[int(np.argmax(Z[f"{spk}_topp"][m]))]
    sc["top"] = str(Z["labels"][Z[f"{spk}_top"][k]]) if Z[f"{spk}_top"][k] >= 0 else "silence"
    cl = (Z["_json"].get("speakers", {}).get(spk, {}) or {}).get("clicks", [])
    sc["clicks"] = sum(1 for c in cl if a <= c[0] <= b)
    return sc


def kind_of(sc, content_min=0.15):
    """The one word for a sound: the strongest group, content first (a laugh with a breath in it is a laugh)."""
    if not sc: return None
    for g in ("laugh",):
        if sc[g] >= content_min: return g
    best = max((g for g in G if g != "music"), key=lambda g: sc[g])
    if sc[best] < 0.08: return "click" if sc.get("clicks") else "noise"
    return best


def is_content(sc, laugh_min=0.15, speech_min=0.5):
    """(laugh_min 0.15: all 8 EP11 candidates over it, 0.18-0.46, are rhythmic voiced bursts on the spectrogram, i.e. laughs)
    Part of the conversation: a listener would miss it if it went (a laugh, or speech the transcript has no words for).
    A gasp / sigh is not: the editor removed 5 of 6 (sound_eval.py)."""
    if not sc: return False
    return sc["laugh"] >= laugh_min or sc["speech"] >= speech_min


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--at", nargs=3, metavar=("SPK", "A", "B"))
    a = ap.parse_args()
    import tqconfig; cfg = tqconfig.load(a.config)
    if a.at:
        sc = label(cfg["work"], a.at[0], float(a.at[1]), float(a.at[2])); print(json.dumps(sc), "->", kind_of(sc), "content" if is_content(sc) else "")
        sys.exit()
    t0 = time.time(); js = run(cfg)
    for s, d in js["speakers"].items():
        from collections import Counter
        c = Counter(e[2] for e in d["events"])
        print(f"{s}: " + ", ".join(f"{g} {n}" for g, n in c.most_common()) + f" | clicks {len(d['clicks'])} | clipping {len(d['clipping'])}")
    print(f"sound_events: {time.time() - t0:.1f}s")
