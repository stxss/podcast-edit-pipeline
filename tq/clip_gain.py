# Audio clip gain per track of one sequence, the way "Audio Gain > Normalize Max Peak" leaves it: one linear gain
# on every clip of a track. The scripting APIs do not expose clip gain, so this edits the project file.
#   python tq/clip_gain.py <project.prproj> "<sequence name>" [--gain A1=1.626 A2=1.4125] [--out file]
# Without --gain/--out it reports the gains found. --out writes the patched project there (never over the input);
# the project must be saved and not open in Premiere when the patched file replaces it.
import argparse, gzip, re, collections, time
ap = argparse.ArgumentParser(); ap.add_argument("project"); ap.add_argument("sequence")
ap.add_argument("--gain", nargs="*", default=[]); ap.add_argument("--out", default=None)
a = ap.parse_args(); t0 = time.time()
x = gzip.open(a.project, "rb").read().decode("utf-8")
want = {k: float(v) for k, v in (g.split("=") for g in a.gain)}

INDEX = {(m.group(1), m.group(2)): m.start() for m in re.finditer(r'\n\t<(\w+) ObjectU?ID="([^"]+)"', x)}   # one pass over the top-level objects
def body(tag, key, val):
    i = INDEX.get((tag, val))
    return x[i:x.index("\n\t</%s>" % tag, i)] if i is not None else None
hit = []
for m in re.finditer(r'\n\t<Sequence ObjectUID="([^"]+)"[^>]*>', x):
    b = x[m.end():x.index("\n\t</Sequence>", m.end())]
    if re.search(r"\n\t\t<Name>%s</Name>" % re.escape(a.sequence), b): hit.append(b)
if len(hit) != 1: raise SystemExit(f"{len(hit)} sequences named {a.sequence!r}")
clip_gain = {}; report = {}
for g in re.findall(r'<TrackGroup [^>]*>\s*<First>[^<]*</First>\s*<Second ObjectRef="(\d+)"/>', hit[0]):
    gb = body("AudioTrackGroup", "ObjectID", g)
    if not gb: continue
    for n, uid in enumerate(re.findall(r'<Track Index="\d+" ObjectURef="([^"]+)"/>', gb)):
        name = "A%d" % (n + 1); tb = body("AudioClipTrack", "ObjectUID", uid)
        ci = re.search(r"<ClipItems[^>]*>.*?<TrackItems[^>]*>(.*?)</TrackItems>", tb, flags=re.S)
        found = collections.Counter()
        for r in (re.findall(r'ObjectRef="(\d+)"', ci.group(1)) if ci else []):
            sub = re.search(r'<SubClip ObjectRef="(\d+)"/>', body("AudioClipTrackItem", "ObjectID", r)).group(1)
            clip = re.search(r'<Clip ObjectRef="(\d+)"/>', body("SubClip", "ObjectID", sub)).group(1)
            cb = body("AudioClip", "ObjectID", clip); cur = re.search(r"<Gain>([^<]+)</Gain>", cb)
            found[round(float(cur.group(1)), 4) if cur else 1.0] += 1
            if name in want: clip_gain[clip] = want[name]
        report[name] = dict(found)
n = 0
def patch(m):
    global n
    if m.group(1) not in clip_gain: return m.group(0)
    b = m.group(0); g = "<Gain>%r</Gain>" % clip_gain[m.group(1)]; n += 1
    if "<Gain>" in b: return re.sub(r"<Gain>[^<]+</Gain>", g, b)
    return b.replace("\n\t</AudioClip>", "\n\t\t" + g + "\n\t</AudioClip>")
y = re.sub(r'\n\t<AudioClip ObjectID="(\d+)"[^>]*>.*?\n\t</AudioClip>', patch, x, flags=re.S) if clip_gain else x
print({"sequence": a.sequence, "gains_found": report, "set": want, "clips_patched": n, "seconds": round(time.time() - t0, 1)})
if a.out:
    if a.out == a.project: raise SystemExit("--out must be a different file")
    with gzip.open(a.out, "wb", compresslevel=6) as f: f.write(y.encode("utf-8"))
    print("wrote", a.out)
