# Turn the audio transitions of one sequence into "Custom Fade" with one fade shape value (the curve slider
# in Effect Controls). Neither UXP nor the QE DOM exposes that value, so this edits the project file.
#   python tq/custom_fades.py <project.prproj> "<sequence name>" [--shape -30] [--tracks A1 A2] [--out file]
# Without --out it only reports. With --out it writes the patched project there (never over the input).
# The project must be saved first and must not be open in Premiere when the patched file replaces it.
import argparse, gzip, re, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("project"); ap.add_argument("sequence")
ap.add_argument("--shape", type=int, default=-30); ap.add_argument("--tracks", nargs="*", default=None, help="A1 A2 ... (default: all audio tracks)")
ap.add_argument("--out", default=None)
ap.add_argument("--frames", type=int, default=None, help="also set every transition to this length (frames at --fps)")
ap.add_argument("--fps", type=float, default=30.0)
a = ap.parse_args(); t0 = time.time()
x = gzip.open(a.project, "rb").read().decode("utf-8")

def obj(tag, key, val):
    """(start, end) of the top-level object <tag ObjectID|ObjectUID="val">"""
    m = re.search(r'\n\t<%s %s="%s"[^>]*>' % (tag, key, re.escape(val)), x)
    if not m: raise SystemExit(f"no {tag} {val}")
    e = x.index("\n\t</%s>" % tag, m.end()); return m.start(), e + len(tag) + 5

seqs = [m for m in re.finditer(r'\n\t<Sequence ObjectUID="([^"]+)"[^>]*>', x)]
hit = []
for m in seqs:
    e = x.index("\n\t</Sequence>", m.end()); body = x[m.end():e]
    if re.search(r"\n\t\t<Name>%s</Name>" % re.escape(a.sequence), body): hit.append((m.group(1), body))
if len(hit) != 1: raise SystemExit(f"{len(hit)} sequences named {a.sequence!r}")
body = hit[0][1]
groups = re.findall(r'<TrackGroup [^>]*>\s*<First>[^<]*</First>\s*<Second ObjectRef="(\d+)"/>', body)
ids = []; per = {}; by_track = {}
for g in groups:
    m = re.search(r'\n\t<AudioTrackGroup ObjectID="%s"[^>]*>' % g, x)
    if not m: continue
    gb = x[m.end():x.index("\n\t</AudioTrackGroup>", m.end())]
    for n, uid in enumerate(re.findall(r'<Track Index="\d+" ObjectURef="([^"]+)"/>', gb)):
        name = "A%d" % (n + 1)
        if a.tracks and name not in a.tracks: continue
        s, e = obj("AudioClipTrack", "ObjectUID", uid); tb = x[s:e]
        ti = re.search(r"<TransitionItems[^>]*>(.*?)</TransitionItems>", tb, flags=re.S)
        refs = re.findall(r'ObjectRef="(\d+)"', ti.group(1)) if ti else []
        per[name] = len(refs); ids += refs; by_track[name] = refs
# ---- lengths: a transition is [Start, End] with Alignment = ticks from Start to the cut. Grow around the cut:
# crossfade N/2 each side, fade in N after the cut, fade out N before it. A pair that would overlap keeps its length.
TPF = round(254016000000 / a.fps); resize = {}; kept_len = 0
if a.frames:
    for name, refs in by_track.items():
        rows = []
        for r in refs:
            k = x.index('<AudioTransitionTrackItem ObjectID="%s"' % r); it = x[k:x.index("</AudioTransitionTrackItem>", k)]
            g = lambda t, d=None: (lambda m: m.group(1) if m else d)(re.search(r"<%s>(.*?)</%s>" % (t, t), it))
            st, en, al = int(g("Start", 0)), int(g("End")), int(g("Alignment", 0))
            cut = st + al; out_, in_ = g("HasOutgoingClip") == "true", g("HasIncomingClip") == "true"
            n = a.frames * TPF
            new = (cut - n // 2, cut + n - n // 2) if (out_ and in_) else ((cut, cut + n) if in_ else (cut - n, cut))
            rows.append([r, (st, en), new, cut])
        rows.sort(key=lambda q: q[1][0]); ok = [True] * len(rows)
        for i in range(len(rows) - 1):
            if rows[i][2][1] > rows[i + 1][2][0]: ok[i] = ok[i + 1] = False
        if rows and rows[0][2][0] < 0: ok[0] = False
        for q, good in zip(rows, ok):
            if good and q[2] != q[1]: resize[q[0]] = (q[2][0], q[2][1], q[3] - q[2][0])
            elif not good: kept_len += 1
want = set(ids); stats = {"constant_power": 0, "custom_fade_changed": 0, "custom_fade_same": 0, "other": 0}
def patch(m):
    if m.group(1) not in want: return m.group(0)
    b = m.group(0)
    if m.group(1) in resize:
        st, en, al = resize[m.group(1)]; stats["resized"] = stats.get("resized", 0) + 1
        b = re.sub(r"\s*<Start>-?\d+</Start>", "", b, count=1)
        b = re.sub(r"<End>-?\d+</End>", ("<Start>%d</Start>\n\t\t\t\t" % st if st else "") + "<End>%d</End>" % en, b, count=1)
        b = re.sub(r"<Alignment>-?\d+</Alignment>", "<Alignment>%d</Alignment>" % al, b, count=1)
    mn = re.search(r"<MatchName>(.*?)</MatchName>", b).group(1)
    if mn == "Custom Fade":
        cur = re.search(r"<FadeShapeValue>(-?\d+)</FadeShapeValue>", b)
        if cur and int(cur.group(1)) == a.shape: stats["custom_fade_same"] += 1; return b
        stats["custom_fade_changed"] += 1
        return re.sub(r"<FadeShapeValue>-?\d+</FadeShapeValue>", "<FadeShapeValue>%d</FadeShapeValue>" % a.shape, b) if cur else \
            b.replace("\n\t</AudioTransitionTrackItem>", "\n\t\t<FadeShapeValue>%d</FadeShapeValue>\n\t</AudioTransitionTrackItem>" % a.shape)
    if mn not in ("Constant Power", "Constant Gain", "Exponential Fade"): stats["other"] += 1; return b
    stats["constant_power"] += 1
    b = re.sub(r"<DisplayName>.*?</DisplayName>", "<DisplayName>Custom Fade</DisplayName>", b)
    b = re.sub(r"<MatchName>.*?</MatchName>", "<MatchName>Custom Fade</MatchName>", b)
    return b.replace("\n\t</AudioTransitionTrackItem>", "\n\t\t<FadeShapeValue>%d</FadeShapeValue>\n\t</AudioTransitionTrackItem>" % a.shape)
y = re.sub(r'\n\t<AudioTransitionTrackItem ObjectID="(\d+)"[^>]*>.*?\n\t</AudioTransitionTrackItem>', patch, x, flags=re.S)
print({"sequence": a.sequence, "transitions_per_track": per, **stats, "frames": a.frames, "length_kept_would_overlap": kept_len, "shape": a.shape, "seconds": round(time.time() - t0, 1)})
if a.out:
    if a.out == a.project: raise SystemExit("--out must be a different file")
    with gzip.open(a.out, "wb", compresslevel=6) as f: f.write(y.encode("utf-8"))
    print("wrote", a.out)
