# Snap word labels to the sound. The forced aligner estimates when each word starts and ends; this pass checks the
# estimate against the speaker's own mic level (10 ms frames) and corrects the cases the level curve settles:
#   start in silence    the label begins before the sound does      -> start moves forward to the onset (search <= FWD s)
#   start inside sound  the sound began a little before the label   -> start moves back to the onset (<= BACK s)
#   end in silence      the label runs on after the sound stopped   -> end moves back to where the sound stops
# A word whose whole label lies in silence moves onto the next burst (if that burst starts before the next word).
# Words are never reordered and never overlap a neighbour; a word with no audible sound in reach is left alone.
import numpy as np

HOP = 0.01
FWD = 0.6      # how far after the label start the real onset may be
BACK = 0.2     # how far before the label start the real onset may be
MIN_LEN = 0.03


def snap(words, db, thr, skip=lambda w: False):
    """words: list of dicts with "start"/"end" (seconds, sorted); db: level per 10 ms frame; thr: speech threshold (dB).
    Edits the words in place, returns how many labels moved by more than one frame. Runs until nothing moves any more
    (a word that shrinks frees room for its neighbour), so a second call changes nothing."""
    orig = [(w["start"], w["end"]) for w in words]
    for _ in range(8):
        before = [(w["start"], w["end"]) for w in words]
        _pass(words, db, thr, skip)
        if before == [(w["start"], w["end"]) for w in words]: break
    return sum(1 for (a, b), w in zip(orig, words) if abs(w["start"] - a) > HOP + 1e-9 or abs(w["end"] - b) > HOP + 1e-9)


def _pass(words, db, thr, skip):
    loud = np.asarray(db) > thr; n = len(loud); moved = 0
    def f(t): return int(round(t / HOP))
    for k, w in enumerate(words):
        if skip(w) or w["end"] - w["start"] < MIN_LEN: continue
        a0, b0 = w["start"], w["end"]
        prev_end = words[k - 1]["end"] if k else 0.0
        nxt = words[k + 1]["start"] if k + 1 < len(words) else n * HOP
        if nxt < b0 or prev_end > a0: continue                      # already overlapping its neighbours: not ours to fix
        i, j = f(a0), min(f(b0), n)
        if i >= n: continue
        a, b = a0, b0
        if not loud[i:i + 4].any():                                 # start in silence
            lim = min(n - 2, f(a0 + FWD), f(nxt) - 3)
            on = next((x for x in range(i, lim) if loud[x] and loud[x:x + 3].sum() >= 2), None)
            if on is not None:
                a = on * HOP
                if a > b0 - MIN_LEN:                                # the whole label was in silence: take the burst
                    e = on
                    while e < min(n - 1, f(nxt)) and e - on < max(8, j - i + 30) and (loud[e] or loud[e + 1:e + 3].any()): e += 1
                    b = max(e * HOP, a + MIN_LEN)
        else:                                                       # start inside sound: walk back to its onset
            x = i; lo = max(f(prev_end), i - f(BACK))
            while x > lo and loud[x - 1]: x -= 1
            if x > lo or x == f(prev_end): a = min(a0, x * HOP)     # reached silence (or the previous word) within reach
        j = min(f(b), n)
        if b == b0 and j - f(a) > 4 and loud[f(a):j].any() and not loud[max(0, j - 4):j].any():   # end in silence (a word with no audible sound at all is left alone)
            y = j
            while y > f(a) + 3 and not loud[y - 1]: y -= 1
            b = max(y * HOP, a + MIN_LEN)
        a = max(a, prev_end); b = min(b, nxt) if nxt > a + MIN_LEN else b
        if b - a < MIN_LEN: continue
        if abs(a - a0) > HOP + 1e-9 or abs(b - b0) > HOP + 1e-9: moved += 1
        w["start"], w["end"] = round(a, 3), round(b, 3)
    return moved
