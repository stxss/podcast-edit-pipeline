# Cut detectors on top of build_edl.py, tuned on an editor's own pass over a real episode.
# Usage: python tq/detect.py <episode> [--score] [--dump]   (tunables: P below, overridden by show.json "detect")
#   writes <work>/detections.json: {"cuts": [[a,b,speaker,kind,text]], "mutes": [[a,b,speaker,kind,text]]}
#   --score compares with the editor's timeline (cfg["editor_truth"]) and prints precision/recall per detector.
# Time base = the reference speaker's audio seconds. Candidates are only proposed inside material the current EDL keeps.
#
# Detectors
#   filler      verbatim [UM]/[UH] tokens. Alone -> cut the token. Glued to a hesitation word ("[UM]But") -> cut both.
#               Glued to a content word ("[UH]technical") -> cut only the filler part, split at the quietest frame.
#               Hesitation words right after (before a pause) or right before ("you know [UH]") go with it.
#   fragment    a short run of hesitation words between two pauses, followed by the real start ("I And | to your point").
#   restart     the same word(s) said again ("we could | we could"), or a loose restart that rejoins the sentence
#               ("it was kind of a | it was a"): cut the first take. Unticked.
#   leftover    a pause of >= 0.8 s (both sides together) left at an existing EDL cut: cut down to the usual pacing.
#   nonspeech   the active mic is loud but nobody says a word (cough, breath, click, laugh, noise).
#   pause       the floor-holder pauses and the only things in the pause are an um/uh (whoever says it, also one the
#               EDL skipped), an off-screen "yeah/right" or a noise: cut the whole pause (the editor takes the filler
#               WITH its pause and cuts a backchannel pause instead of leaving a muted hole). Replaces the smaller
#               filler / nonspeech candidates inside it.
#   backchannel (mute) a speaker's isolated "yeah/right/hmm" or wordless mic noise while the other holds the floor.
#   noise       (mute) a cough/breath/noise on the mic of a speaker who isn't talking; short+loud = pre-ticked.
import json, os, sys, argparse, bisect, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import verbatim as VB
import truth as TR

HOP = 0.01; FPS = 30
HESIT = {"and", "but", "so", "i", "you", "know", "like", "mean", "the", "a", "to", "that", "it's", "we", "because",
         "okay", "ok", "well", "just", "um", "uh", "this", "it", "in", "of", "or", "what", "my", "there's", "anyways",
         "anyway", "yeah", "then", "now", "right"}
BACKCH = {"yeah", "right", "mm", "hmm", "mhm", "mmhmm", "okay", "ok", "sure", "exactly", "yep", "true", "totally",
          "uhhuh", "yes", "nice", "wow", "oh"}
P = dict(  # tunables (seconds / dB)
    pause_before=0.25, pause_after=0.25, frag_max_words=3, frag_max_span=1.5, frag_next_within=2.5,
    restart_gap=0.25, restart_max=3,
    ns_min=0.12, ns_max=2.5, ns_margin_db=6.0, ns_word_pad=0.12,
    bc_iso=1.0, bc_other_within=1.2, bc_max=1.2,
    edge_tail=0.03, edge_head=0.03,
    filler_min=0.30,            # shorter filler cuts were mostly left in by the editor
    frag_min=0.30,
    ns_max_cut=0.55, ns_word_near=3.2,   # real coughs/breaths sit in a pause between words; long word-free stretches are transcript holes
    restart_on=True,            # offered unticked: the editor cuts some restarts, but an exact-repeat rule alone matched few of his cuts
    restart_loose_words=6, restart_loose_gap=0.15,
    lo_min=0.8, lo_keep_after=0.20, lo_keep_before=0.14,   # leftover pause at a cut join (an editor's second pass cut the 0.8-1.4 s ones)
    lo_tick=1.0,
    lo_loud_max=0.08,           # share of the kept part that may be loud speech (not filler / backchannel) on any mic                # this much quiet left across a join -> pre-ticked
    bc_audible_db=10.0,         # backchannel must be audible on its own mic
    nm_min=0.15, nm_max=2.5,    # wordless noise on a mic while the OTHER speaker talks -> mute
    # Every speaker by default: coughs etc. on the mic of whoever isn't talking. Muting the idle mic is safe: the talker's
    # own mic carries the voice, so it only removes that track's cough/noise/bleed. On a real episode neither loudness,
    # length nor own-vs-other mic level separated the ones the editor muted from the rest.
    nm_speakers=None,           # speakers that get noise mutes; None = all
    nm_cough_db=15.0,           # noise mute this loud (dB over the mic threshold) and this short -> high (pre-ticked)
    nm_cough_max=1.2,
    pz_min_gap=0.6, pz_max_gap=3.0,   # pause between two real words that can become a "pause" cut
    pz_min_cut=0.30,                  # shorter than this is a micro-trim
    pz_keep_after=0.10, pz_keep_before=0.08,   # left around the cut; build_edl's tail/head pacing refines it
    pz_tick_noise=True,               # pre-tick pauses that only hold a noise (clean edges only)
    pz_noise_db=10.0,                 # a wordless sound this far over a mic's threshold counts as something to remove
    edge_quiet_min=0.08,        # quieter gap than this at an edge -> "tight": never pre-ticked, the editor decides
    edge_quiet_floor=0.04,      # no quiet gap at all -> try a valley
    valley_db=18.0,             # a dip this far below the sound on both sides can take a (tight) cut edge; if the words run together there's no clean cut
)

def idx(t): return int(round(t / HOP))

class Ctx:
    def __init__(self, cfg, edl_file="edl.json"):
        self.cfg = cfg; W = cfg["work"]; self._ix = {}
        self.E = json.load(open(os.path.join(W, edl_file)))
        self.kept = TR.union([[a / FPS, b / FPS] for a, b in self.E["segments"]])
        import tqconfig
        self.S = tqconfig.speakers(cfg)
        self.audio = {s: TR.union([[a / FPS, b / FPS] for a, b in self.E["audio"][s]]) for s in self.S}
        from vadlib import shift, load_db
        self.db = {s: shift(load_db(os.path.join(W, s)), idx(tqconfig.shift_s(cfg, s))) for s in self.S}
        self.N = min(len(v) for v in self.db.values())
        self.thr = cfg["mic_threshold_db"]
        self.words = {s: [w for w in VB.load(cfg, s)] for s in self.S}
        self.raw = {s: list(v) for s, v in self.words.items()}   # unfiltered: short backchannels fail the bleed test
        # drop transcript words where the mic wasn't active (bleed / hallucination), like build_edl
        for s in self.S:
            act = self.db[s][:self.N] > self.thr[s]
            # bleed = the mic never really opens. Smeared tokens (0.96 s for a 0.25 s word) have a low active
            # fraction but a clear peak, so keep a word if either test passes.
            def real(w):
                i, j = idx(w["s"]), max(idx(w["e"]), idx(w["s"]) + 1)
                return j < self.N and (act[i:j].mean() >= 0.3 or self.db[s][i:j].max() > self.thr[s] + 10)
            self.words[s] = [w for w in self.words[s] if real(w)]
        # Premiere's own Speech to Text (<spk>_tr_premiere.json, from ppro_premiere_transcribe on the speaker's audio
        # subclip) tags fillers as "disfluency". It finds some Whisper misses and vice versa (an episode: 32 vs 54 the
        # other one lacked), so the ones Whisper has no word for become filler tokens here: they feed the filler and
        # pause candidates like any other um/uh.
        self.premiere_fillers = {}
        for s in self.S:
            f = os.path.join(W, f"{s}_tr_premiere.json")
            if not os.path.exists(f): continue
            sh = tqconfig.shift_s(cfg, s); add = []
            for g in json.load(open(f, encoding="utf-8")).get("segments", []):
                for w in g.get("words", []):
                    if "disfluency" not in (w.get("tags") or []): continue
                    a, b = w["start"] + sh, w["start"] + w["duration"] + sh
                    # only a real, normally timed word of ours blocks it: Whisper often writes a "-" token or stretches a
                    # neighbouring word / number over an um it did not hear
                    if any(x["n"] and x["e"] - x["s"] < 0.8 and min(b, x["e"]) - max(a, x["s"]) > 0.3 * min(b - a, x["e"] - x["s"]) for x in self.raw[s]): continue
                    t = {"spk": s, "s": a, "e": b, "raw": "[UM?]", "w": "", "n": "", "fillers": ["um"], "g": -1, "punct_end": False, "premiere": True}
                    i0, i1 = idx(a), max(idx(b), idx(a) + 1)
                    j0, j1 = max(0, i0 - 10), min(self.N, i1 + 10)   # Premiere's word times are loose: a voiced peak near it
                    if j1 > j0 and self.db[s][j0:j1].max() > self.thr[s] + 6: add.append(t)
            self.premiere_fillers[s] = len(add)
            junk = lambda x: not x["n"] and not x["fillers"] and any(min(t["e"], x["e"]) > max(t["s"], x["s"]) for t in add)   # "-" tokens it replaces
            self.raw[s] = sorted([x for x in self.raw[s] if not junk(x)] + add, key=lambda w: w["s"])
            self.words[s] = sorted([x for x in self.words[s] if not junk(x)] + add, key=lambda w: w["s"])
        self.all = sorted(sum((self.words[s] for s in self.S), []), key=lambda w: w["s"])
        # every mic below threshold = a place where a cut can land
        self.quiet = np.logical_and.reduce([self.db[s][:self.N] < self.thr[s] for s in self.S])

    def token_ok(self, s, w):
        """Word timing looks trustworthy: short, or mostly voiced on its own mic. CrisperWhisper sometimes smears a token
        over the pause before it and shifts the next words one burst early."""
        d = w["e"] - w["s"]
        if d < 0.35: return True
        i, j = idx(w["s"]), idx(w["e"])
        return (self.db[s][i:j] > self.thr[s]).mean() >= 0.3

    def quiet_run(self, t, reach=0.3):
        """(start, end) of the quiet stretch around t (both mics), or None if t is in sound."""
        i = idx(t)
        if i <= 0 or i >= self.N or not self.quiet[i]: return None
        lo = hi = i; lim = int(reach / HOP)
        while lo > 0 and i - lo < lim and self.quiet[lo - 1]: lo -= 1
        while hi < self.N - 1 and hi - i < lim and self.quiet[hi + 1]: hi += 1
        return lo * HOP, (hi + 1) * HOP

    def snap_edge(self, t, search=0.12):
        """Nearest quiet stretch (both mics) of >= edge_quiet_floor within +-search s: (middle, length), else (None, 0)."""
        best = None
        for k in range(0, int(search / HOP) + 1):
            for tt in (t - k * HOP, t + k * HOP):
                r = self.quiet_run(tt)
                if r and r[1] - r[0] >= P["edge_quiet_floor"]:
                    m = (r[0] + r[1]) / 2
                    if best is None or abs(m - t) < abs(best[0] - t): best = (m, r[1] - r[0])
            if best is not None: return best
        # no silent gap: accept a clear valley (>= valley_db below the sound on both sides) -> tight edge
        if not hasattr(self, "lvl"): self.lvl = np.max([self.db[s][:self.N] - self.thr[s] for s in self.S], axis=0)
        lvl = self.lvl
        i0, i1 = idx(t - 0.06), idx(t + 0.06)
        if i0 < 15 or i1 > self.N - 15: return None, 0.0
        m = i0 + int(np.argmin(lvl[i0:i1]))
        left, right = lvl[m - 15:m].max(), lvl[m + 1:m + 16].max()
        if min(left, right) - lvl[m] >= P["valley_db"]: return m * HOP, 0.0
        return None, 0.0

    def sound_span(self, s, a, b, back=0.25, fwd=0.35):
        """Grow [a,b] to the whole sound burst(s) it touches on this mic. Aligned word starts are reliable;
        CTC alignment marks ends short, so the cut must run to where the sound actually stops."""
        th = self.thr[s]; i = idx(a); j = idx(b)
        lo = i
        while lo > 0 and i - lo < back / HOP and self.db[s][lo - 1] > th: lo -= 1
        hi = j
        while hi < self.N - 1 and hi - j < fwd / HOP and self.db[s][hi] > th: hi += 1
        return lo * HOP, hi * HOP

    def other(self, s): return [x for x in self.S if x != s]
    # "does any of these words overlap (a, b)?" by bisection: starts sorted + running max of the ends (built on first use,
    # after __init__ has settled the word lists)
    def _spans(self, key, ws):   # ws: a function giving the words
        if key not in self._ix:
            ws = sorted((w["s"], w["e"]) for w in ws()); self._ix[key] = ([x for x, _ in ws], list(itertools.accumulate((y for _, y in ws), max)))
        return self._ix[key]
    def _overlap(self, key, ws, a, b):   # some word with start < b and end > a
        st, mx = self._spans(key, ws); k = bisect.bisect_left(st, b); return k > 0 and mx[k - 1] > a
    def isolated_bc(self, w):   # "yeah" with none of that speaker's real words within 1 s
        s = w["spk"]
        return w["n"] in BACKCH and not self._overlap(("real", s), lambda: [x for x in self.raw[s] if x["n"] and x["n"] not in BACKCH], w["s"] - 1.0, w["e"] + 1.0)
    def in_kept(self, a, b, iv=None): return TR.overlap(a, b, iv or self.kept) >= 0.5 * (b - a)
    def talking(self, s, a, b, pad=0.0):
        if isinstance(s, list): return any(self.talking(x, a, b, pad) for x in s)
        return self._overlap(("talk", s), lambda: [w for w in self.words[s] if w["w"] or w["fillers"]], a - pad, b + pad)
    def peak(self, s, a, b):
        i, j = idx(a), max(idx(b), idx(a) + 1)
        return float(self.db[s][i:j].max()) - self.thr[s]
    def quietest(self, s, a, b):
        i, j = idx(a), max(idx(b), idx(a) + 1)
        return (i + int(np.argmin(self.db[s][i:j]))) * HOP

def gap_before(ws, i): return ws[i]["s"] - ws[i - 1]["e"] if i > 0 else 9.0
def gap_after(ws, i): return ws[i + 1]["s"] - ws[i]["e"] if i + 1 < len(ws) else 9.0
def text(ws, i, j): return " ".join(w["raw"] for w in ws[i:j])

def det_filler(c, s):
    ws = c.words[s]; out = []; used = set()
    for i, w in enumerate(ws):
        if not w["fillers"] or i in used: continue
        if not all(c.token_ok(s, ws[k]) for k in (i - 1, i + 1) if 0 <= k < len(ws)): continue   # neighbours smeared -> timing unreliable
        raw = w["raw"]; a, b = w["s"], w["e"]
        lead = raw.startswith("[")
        if w["n"] == "" or w["n"] in HESIT:
            pass                                            # cut the whole token
        elif lead:                                          # "[UH]technical": cut the filler part only
            b = c.quietest(s, a + 0.12, max(a + 0.13, b - 0.18))
        else:                                               # "go[UM]": cut the trailing filler
            a = c.quietest(s, a + 0.15, max(a + 0.16, b - 0.12))
        j = i + 1
        # absorb hesitation words after it when a pause follows them (the real start comes after the pause)
        if lead and (w["n"] == "" or w["n"] in HESIT):
            k = j
            while k < len(ws) and k - j < 2 and (ws[k]["n"] in HESIT or ws[k]["fillers"]) and ws[k]["s"] - ws[k - 1]["e"] < 0.8:
                if gap_after(ws, k) >= P["pause_after"]: j = k + 1; b = ws[k]["e"]
                k += 1
        # absorb "you know" / "and" / "I mean" right before it if a pause precedes them
        k = i - 1; a0 = a
        while k >= 0 and i - k <= 2 and ws[k]["n"] in {"and", "know", "you", "mean", "i", "so", "but", "like"} and ws[k + 1]["s"] - ws[k]["e"] < 0.6:
            if gap_before(ws, k) >= P["pause_before"]: a0 = ws[k]["s"]
            k -= 1
        a = a0
        used.update(range(i, j))
        a, b = c.sound_span(s, a, b)
        if b - a < P["filler_min"] * 0.7: continue
        out.append([a - P["edge_head"], b + P["edge_tail"], s, "filler", text(ws, max(0, i - 1), j + 1)])
    return out

def det_fragment(c, s):
    ws = c.words[s]; out = []
    i = 0
    while i < len(ws):
        if gap_before(ws, i) < P["pause_before"] or ws[i]["fillers"]: i += 1; continue
        j = i
        while j < len(ws) and j - i < P["frag_max_words"] and ws[j]["n"] in HESIT and not ws[j]["fillers"]:
            if gap_after(ws, j) >= P["pause_after"] and j + 1 < len(ws) and ws[j + 1]["s"] - ws[i]["s"] <= P["frag_next_within"] + (ws[j]["e"] - ws[i]["s"]):
                span = ws[j]["e"] - ws[i]["s"]
                nxt = ws[j + 1]
                # the restart must not itself be a hesitation-only tail, and the other speaker must be quiet
                if span <= P["frag_max_span"] and nxt["s"] - 0.10 - ws[i]["s"] >= P["frag_min"] and not ws[j]["punct_end"] and not c.talking(c.other(s), ws[i]["s"], nxt["s"], 0.1):
                    out.append([ws[i]["s"] - P["edge_head"], nxt["s"] - 0.10, s, "fragment", text(ws, max(0, i - 1), j + 2)])
                    i = j; break
            j += 1
        i += 1
    return out

def det_restart(c, s):
    """The same word(s) said again after a break ("we could | we could"): cut the first take.
    Also loose restarts that rejoin the sentence ("it was kind of a | it was a"): first word repeated within
    restart_loose_words, a break before the repeat, and the word after the repeat already said in the first take."""
    ws = c.words[s]; out = []; used = -1
    for i in range(len(ws)):
        if i <= used: continue
        hit = None
        for k in range(1, P["restart_max"] + 1):
            if i + 2 * k > len(ws): break
            A = [w["n"] for w in ws[i:i + k]]; B = [w["n"] for w in ws[i + k:i + 2 * k]]
            if A != B or not all(A): continue
            g = ws[i + k]["s"] - ws[i + k - 1]["e"]
            if g > 1.5: continue
            if g < P["restart_gap"] or (k == 1 and A[0] in BACKCH): continue   # no break = a natural "I, I" / "twenty twenty"
            hit = (i + k, "restart"); break
        if hit is None and ws[i]["n"]:
            for j in range(i + 2, min(len(ws) - 1, i + P["restart_loose_words"] + 1)):
                if ws[j]["n"] != ws[i]["n"] or ws[j]["s"] - ws[i]["s"] > 3.0: continue
                if gap_before(ws, j) < P["restart_loose_gap"]: break
                if ws[j + 1]["n"] and ws[j + 1]["n"] in {w["n"] for w in ws[i + 1:j]}: hit = (j, "restart~")
                break
        if hit:
            j, why = hit
            out.append([ws[i]["s"] - P["edge_head"], ws[j]["s"] - 0.08, s, "restart", ("(loose) " if why == "restart~" else "") + text(ws, max(0, i - 1), j + (j - i) + 1)])
            used = j - 1
    return out

def det_leftover(c):
    """A pause that survives next to an existing EDL cut: from the last real word before the join to the first real word
    after it (fillers, isolated backchannels, breaths and noise don't count as words) adds up to >= lo_min s of kept time.
    An editor's second pass took these out. One candidate across the join, leaving the usual pacing."""
    isolated_bc = c.isolated_bc
    # any spoken word counts (numbers have an empty norm; raw, not bleed-filtered: a quiet stutter is
    # still speech) - only fillers and isolated backchannels don't
    real = sorted([w for s_ in c.S for w in c.raw[s_] if (w["n"] or w["w"].strip(",.;:!?-")) and not isolated_bc(w)], key=lambda w: w["s"])
    st = [w["s"] for w in real]; out = []
    import bisect
    seg = c.E["segments"]
    for k in range(len(seg) - 1):
        jb, ja = seg[k][1] / FPS, seg[k + 1][0] / FPS          # source time where the join cuts out / comes back in
        i = bisect.bisect_right(st, jb) - 1
        while i >= 0 and real[i]["e"] > jb + 0.05: i -= 1       # a word cut by the join itself is not "before" it
        j = bisect.bisect_left(st, ja - 0.05)
        if i < 0 or j >= len(real): continue
        # word end by sound (aligned ends run short), but a breath / noise right after the word is not the word
        A = min(c.sound_span(real[i]["spk"], real[i]["s"], real[i]["e"], back=0.0)[1], real[i]["e"] + 0.12); B = real[j]["s"]
        if A < seg[k][0] / FPS or B > seg[k + 1][1] / FPS: continue   # the word is further away than the next/previous join
        left, right = max(0.0, jb - A), max(0.0, B - ja)
        if left + right < P["lo_min"]: continue
        a, b = A + P["lo_keep_after"], B - P["lo_keep_before"]
        if max(0.0, jb - a) + max(0.0, b - ja) < P["pz_min_cut"]: continue
        if a >= jb - 1 / FPS: a = ja          # nothing left to take before the join: the candidate starts after it
        if b <= ja + 1 / FPS: b = jb          # ... or ends before it
        if b - a < P["pz_min_cut"] / 2: continue
        # by sound: in the kept part, no mic may be loud except over that speaker's fillers / isolated backchannels
        # (a smeared or missing word label - "2023," over 1.4 s - must not make real speech look like a pause)
        parts = [(max(a, p_), min(b, q_)) for p_, q_ in c.kept if q_ > a and p_ < b]
        bad = False
        for s_ in c.S:
            ok = np.zeros(c.N, bool)
            for w in c.raw[s_]:
                if (w["fillers"] and not w["n"]) or isolated_bc(w): ok[max(0, idx(w["s"] - 0.1)):idx(w["e"] + 0.15)] = True
            v = np.concatenate([(c.db[s_][idx(x):idx(y)] > c.thr[s_] + P["ns_margin_db"]) & ~ok[idx(x):idx(y)] for x, y in parts if y > x] or [np.zeros(0, bool)])
            if v.size and v.mean() > P["lo_loud_max"]: bad = True
        if bad: continue
        out.append([round(a, 3), round(b, 3), real[i]["spk"], "leftover", "pause %.1f s left at a cut (%.1f before + %.1f after) | %s | %s" % (left + right, left, right, real[i]["raw"], real[j]["raw"])])
    return out

def det_nonspeech(c):
    """Loud on a mic, no word from anyone. Picture cut if the other speaker is quiet, else an audio mute."""
    from vadlib import runs, close
    cuts, mutes = [], []
    cover = np.zeros(c.N, bool)
    for w in sum((c.raw[s] for s in c.S), []):      # any transcript word counts as speech here (never cut a word as 'noise')
        cover[max(0, idx(w["s"] - P["ns_word_pad"])):idx(w["e"] + P["ns_word_pad"])] = True
    for s in c.S:
        loud = (c.db[s][:c.N] > c.thr[s] + P["ns_margin_db"]) & ~cover
        from vadlib import runs, close
        loud = close(loud, 8)
        for a, b in runs(loud):
            A, B = a * HOP, b * HOP; d = B - A
            if not (P["ns_min"] <= d <= P["ns_max"]): continue
            if not c.in_kept(A, B, c.audio[s]): continue
            before = [w["e"] for w in c.all if w["e"] <= A + 0.01]; after = [w["s"] for w in c.all if w["s"] >= B - 0.01]
            if not before or not after or A - before[-1] > P["ns_word_near"] or after[0] - B > P["ns_word_near"]: continue
            o = c.other(s)
            if c.talking(o, A, B, 0.15):
                continue                                   # handled by the mute pass below
            elif c.in_kept(A, B) and d <= P["ns_max_cut"]:
                cuts.append([A - 0.05, B + 0.05, s, "nonspeech", ""])
    # mute pass: this mic is loud, its owner says nothing (raw transcript), the other speaker is talking
    for s in P["nm_speakers"]:
        own = np.zeros(c.N, bool)
        for w in c.raw[s]:
            # an ISOLATED backchannel counts as noise here; a "yeah / right / okay" inside the speaker's own sentence
            # ("yeah, so ...") is speech (muting it chopped the start of turns)
            if c.isolated_bc(w): continue
            own[max(0, idx(w["s"] - P["ns_word_pad"])):idx(w["e"] + P["ns_word_pad"])] = True
        loud = close((c.db[s][:c.N] > c.thr[s] + P["ns_margin_db"]) & ~own, 15)
        for a, b in runs(loud):
            A, B = a * HOP, b * HOP
            if not (P["nm_min"] <= B - A <= P["nm_max"]): continue
            if not c.in_kept(A, B, c.audio[s]): continue
            if c.talking(c.other(s), A, B, 0.15):
                mutes.append([A - 0.05, B + 0.08, s, "noise", "cough/noise" if c.peak(s, A, B) >= P["nm_cough_db"] and B - A <= P["nm_cough_max"] else ""])
    return cuts, mutes

def det_backchannel(c, s):
    ws = c.raw[s]; o = c.other(s); out = []
    i = 0
    while i < len(ws):
        j = i
        while j < len(ws) and ws[j]["n"] in BACKCH and (j == i or ws[j]["s"] - ws[j - 1]["e"] < 0.4): j += 1
        if j > i:
            a, b = ws[i]["s"], ws[j - 1]["e"]
            iso = gap_before(ws, i) >= P["bc_iso"] and (j >= len(ws) or ws[j]["s"] - b >= P["bc_iso"])
            if iso and b - a <= P["bc_max"] and c.peak(s, a, b) > P["bc_audible_db"] and c.talking(o, a, b, P["bc_other_within"]) and c.in_kept(a, b, c.audio[s]):
                out.append([a - 0.05, b + 0.08, s, "backchannel", text(ws, i, j)])
            i = j
        else: i += 1
    return out

def det_pause(c):
    """The pause between two real words when it holds a filler, an isolated backchannel or a noise."""
    isolated_bc = c.isolated_bc
    junk = []; real = []
    for s in c.S:
        seen = {(w["s"], w["e"]) for w in c.words[s]}
        for w in c.raw[s]:
            if w["fillers"] and not w["n"]: junk.append((w, "filler"))
            elif isolated_bc(w): junk.append((w, "backchannel"))
            elif w["n"] and (w["s"], w["e"]) in seen: real.append(w)      # bleed-filtered words only
    real.sort(key=lambda w: w["s"]); out = []
    ends = np.maximum.accumulate([w["e"] for w in real]) if real else []
    for i in range(len(real) - 1):
        A0 = float(ends[i]); B0 = real[i + 1]["s"]; gap = B0 - A0
        if not (P["pz_min_gap"] <= gap <= P["pz_max_gap"]): continue
        inside = [(w, k) for w, k in junk if w["s"] < B0 and w["e"] > A0 and w["s"] >= A0 - 0.05 and c.in_kept(w["s"], w["e"])]   # still in the edit
        A = c.sound_span(real[i]["spk"], real[i]["s"], A0, back=0.0)[1] + P["pz_keep_after"]; B = B0 - P["pz_keep_before"]
        if inside: A = max(A0, min(A, min(w["s"] for w, _ in inside)))     # a filler glued to the word: the cut starts at the filler
        if B - A < P["pz_min_cut"] or not c.in_kept(A, B): continue
        noise = max(c.peak(s, A, B) for s in c.S) >= P["pz_noise_db"]
        if not inside and not noise: continue
        kinds = sorted({k for _, k in inside}) or ["noise"]
        txt = "pause %.1f s: " % gap + " ".join(w["raw"] for w, _ in sorted(inside, key=lambda q: q[0]["s"])) + ("" if inside else "noise")
        out.append([A, B, real[i]["spk"], "pause", "(" + "+".join(kinds) + ") " + real[i]["raw"] + " | " + txt + " | " + real[i + 1]["raw"]])
    return out

def confidence(x):
    """high = pre-ticked in the review panel; medium/low = shown unticked. From hit rates measured against an editor's own pass."""
    k, d = x[3], x[1] - x[0]
    if k == "pause" and "[no gap]" not in str(x[4]):
        # measured against an editor's final timeline: 69% of these pauses were gone, with a filler/backchannel or only a noise
        if "filler" in x[4].split(")")[0] or "backchannel" in x[4].split(")")[0]: return "high"
        return "high" if P["pz_tick_noise"] and not str(x[4]).startswith("[tight edge]") else "medium"
    if k == "leftover":
        m = __import__("re").match(r"pause ([0-9.]+)", str(x[4])); return "high" if m and float(m.group(1)) >= P["lo_tick"] else "medium"
    if k == "restart": return "medium"
    if str(x[4]).startswith("[tight edge]"): return "tight"
    if k == "filler": return "high" if d >= 0.7 else ("medium" if d >= 0.45 else "low")
    if "backchannel" in k.split("+"): return "high"     # also when merged with a noise next to it
    if k == "noise": return "high" if x[4] == "cough/noise" else "medium"   # cough/noise on the mic of a speaker who isn't talking
    if k == "nonspeech": return "medium" if 0.2 <= d <= 0.5 else "low"
    return "low"

def clip_to(cands, iv):
    out = []
    for c in cands:
        for x, y in TR.inter([[c[0], c[1]]], iv):
            if y - x >= 0.06: out.append([round(x, 3), round(y, 3)] + c[2:])
    return out

def run(cfg, edl_file="edl.json"):
    c = Ctx(cfg, edl_file)
    cuts = []; mutes = []
    for s in c.S:
        cuts += det_filler(c, s) + det_fragment(c, s) + (det_restart(c, s) if P["restart_on"] else [])
        mutes += det_backchannel(c, s)
    ns_c, ns_m = det_nonspeech(c)
    cuts += ns_c; mutes += ns_m
    pz = det_pause(c)
    cuts = [x for x in cuts if not any(p[0] - 0.15 <= x[0] and x[1] <= p[1] + 0.15 for p in pz)] + pz   # the pause cut covers them
    ok = []
    for x in cuts:     # every cut edge must land in a real quiet gap (both mics), snapped to its middle
        (a2, qa), (b2, qb) = c.snap_edge(x[0]), c.snap_edge(x[1])
        if x[3] == "pause" and (a2 is None or b2 is None):   # a pause cut is still offered when an edge has no gap: unticked
            a2, qa = (x[0], 0.0) if a2 is None else (a2, qa); b2, qb = (x[1], 0.0) if b2 is None else (b2, qb); x = x[:4] + ["[no gap] " + x[4]]
        if a2 is None or b2 is None or b2 - a2 < 0.08: continue
        if x[3] != "nonspeech" and c.quiet[idx(a2):idx(b2)].all(): continue   # nothing audible left to remove
        y = [a2, b2] + x[2:]
        if min(qa, qb) < P["edge_quiet_min"]:
            if x[3] == "restart": continue          # a restart without a clean gap is a natural repeat, not a retake
            y[4] = "[tight edge] " + y[4]
        ok.append(y)
    cuts = clip_to(sorted(ok), c.kept)
    lo = det_leftover(c)      # the whole leftover pause replaces smaller candidates inside it (like "pause")
    cuts = sorted([x for x in cuts if not any(p[0] - 0.15 <= x[0] and x[1] <= p[1] + 0.15 for p in lo)] + lo)
    merged = []
    for m in sorted(mutes, key=lambda m: (c.S.index(m[2]), m[0])):
        if merged and merged[-1][2] == m[2] and m[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], m[1]); merged[-1][3] = "+".join(sorted(set(merged[-1][3].split("+") + [m[3]]))); merged[-1][4] = (merged[-1][4] + " " + m[4]).strip()
        else: merged.append(list(m))
    mutes = [[round(m[0], 3), round(m[1], 3)] + m[2:] for m in merged]
    cuts = [x + [confidence(x)] for x in cuts]
    mutes = [m + [confidence(m)] for m in mutes]
    sounds(c, cuts, mutes)
    return c, cuts, mutes

# What the sound is (tq/sound_events.py: AST AudioSet classes + click/clipping scans, when <work>/sound_events.npz exists).
# Measured on the editor's own decisions (tq/sound_eval.py): the old loud+short "cough/noise" pre-tick hit 50% on his
# timelines; on EP08 he reversed 17 pre-ticked noise mutes and AST hears speech in all 17 (words the transcript missed).
# So: a laugh, or speech the transcript has no words for, is never a mute or a cut by default and is not asked about
# ("[sounds: laugh ...]" / "[sounds: speech ...]" at the start of the note, confidence low; review.py reads it).
# A sound that is clearly noise (cough, throat, sniff, gasp/sigh, mouth, click) is named in the note.
def sounds(c, cuts, mutes):
    try:
        import sound_events as SE
    except Exception:
        return
    W = c.cfg["work"]
    if SE.label(W, c.S[0], 0, 1) is None: return
    # each candidate is judged on its exact span (AST hears nothing around it): mutes on their own mic, cuts on every mic
    spans = [(m[2], m[0], m[1]) for m in mutes if m[2] in c.S] + [(s, x[0], x[1]) for x in cuts for s in c.S]
    try: SE.classify_spans(c.cfg, spans)
    except Exception as e: print("sound_events: exact spans failed (%s); using the 1 s timeline" % e)
    def tag(x, g, v, s): x[4] = f"[sounds: {g} {v:.2f} {s}] " + x[4]; x[5] = "low"
    for m in mutes:
        if m[2] not in c.S: continue
        sc = SE.label(W, m[2], m[0], m[1]); k = SE.kind_of(sc)
        if sc["laugh"] >= 0.15: tag(m, "laugh", sc["laugh"], m[2]); continue
        # untranscribed speech: only for a sound with no words (a "yeah"/"right" backchannel IS speech and still goes)
        if m[3] == "noise" and sc["speech"] >= 0.5: tag(m, "speech", sc["speech"], m[2]); continue
        m[4] = (m[4] + f" ({k}: {sc['top']})").strip()
        # a gasp / sigh: the editor kept 4 of 5 on his timelines (sound_eval.py) -> asked, not pre-ticked
        if k == "gasp" and m[5] == "high": m[5] = "medium"
        # pre-ticked only when the model positively hears noise (cough / throat / sneeze / sniff / mouth / click >= 0.2):
        # a sound it can't name, the editor removed half the time (sound_eval.py) -> asked (EP11 38:52: a muted reaction)
        if m[3] == "noise" and m[5] == "high" and max(sc[g] for g in ("cough", "sniff", "mouth", "click")) < 0.2: m[5] = "medium"
    for x in cuts:
        best = None
        for s in c.S:
            sc = SE.label(W, s, x[0], x[1])
            if sc["laugh"] >= 0.15 and (not best or sc["laugh"] > best[1]): best = ("laugh", sc["laugh"], s)
            # a picture cut of a wordless sound that is speech removes a word the transcript missed
            elif x[3] == "nonspeech" and sc["speech"] >= 0.5 and not best: best = ("speech", sc["speech"], s)
        if best: tag(x, *best)

def report(cfg, cuts, mutes, dump=False, ctx=None):
    global Cx; Cx = ctx
    t = TR.load(cfg)
    kinds = sorted({x[3] for x in cuts})
    print(f"{'detector':12} cands  hit   fp other  prec | targets covered recall  s_hit/s_target")
    for k in kinds + ["ALL"]:
        cs = [x for x in cuts if k == "ALL" or x[3] == k]
        r, rows = TR.score(cs, t["extra_removed"], t["his_kept"])
        print(f"{k:12} {r['cands']:5} {r['hit']:4} {r['fp']:4} {r['other']:5} {r['precision']:5} | {r['targets']:7} {r['targets_covered']:7} {r['recall']:6}  {r['seconds_hit']}/{r['seconds_target']}")
        if dump and k != "ALL":
            for row in rows: print("   ", row[-2].upper(), row[0], row[1], row[2], row[4][:80], row[-1])
    # restored spots we'd cut again
    rest = [x for x in cuts if TR.overlap(x[0], x[1], t["restored"]) > 0.05]
    for conf in ("high", "medium", "low"):
        cs = [x for x in cuts if x[-1] == conf]
        r, _ = TR.score(cs, t["extra_removed"], t["his_kept"])
        print(f"  conf={conf:6} cands {r['cands']:3} hit {r['hit']:3} fp {r['fp']:3} prec {r['precision']}  seconds {r['seconds_hit']}")
    print("cuts touching his restores:", len(rest), [x[:2] + [x[3]] for x in rest])
    for s in Cx.S:
        his_audio_kept = TR.minus(t["my_audio"][s], t["muted"][s])
        ms = [m for m in mutes if m[2] == s]
        for k in sorted({m[3] for m in ms}) + ["ALL"]:
            mm = [m for m in ms if k == "ALL" or m[3] == k]
            r, rows = TR.score(mm, t["muted"][s] + t["extra_removed"], his_audio_kept)
            print(f"MUTE {s:4} {k:11} cands {r['cands']:3} hit {r['hit']:3} fp {r['fp']:3} prec {r['precision']} | muted targets {len(t['muted'][s])}")
            if dump and k != "ALL":
                for row in rows: print("   ", row[-2].upper(), row[0], row[1], row[4][:60], row[-1])
        aud = [r for r in t["muted"][s] if float(Cx.db[s][int(r[0] / HOP):int(r[1] / HOP)].max()) > Cx.thr[s]]
        cov = sum(1 for x, y in aud if TR.overlap(x, y, [m[:2] for m in ms]) >= 0.3 * (y - x))
        print(f"MUTE {s} recall (audible targets): {cov}/{len(aud)}  (all targets {len(t['muted'][s])})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--score", action="store_true"); ap.add_argument("--dump", action="store_true")
    ap.add_argument("--edl", default="edl.json", help="EDL to read (e.g. edl.pre-review.json for scoring an edited episode)")
    ap.add_argument("--out", default="detections.json", help="output file in the work dir (use another name to keep a review's detections)")
    a = ap.parse_args()
    import tqconfig; cfg = tqconfig.load(a.config)
    for k, v in tqconfig.show(cfg).get("detect", {}).items(): P[k] = v
    if P["nm_speakers"] is None: P["nm_speakers"] = tqconfig.speakers(cfg)
    sys.path.insert(0, HERE); os.chdir(cfg["work"])
    c, cuts, mutes = run(cfg, a.edl)
    json.dump({"params": P, "cuts": cuts, "mutes": mutes}, open(os.path.join(cfg["work"], a.out), "w"), indent=0)
    print(f"{len(cuts)} cut candidates, {len(mutes)} mute candidates -> {a.out}")
    if a.score: report(cfg, cuts, mutes, a.dump, c)
