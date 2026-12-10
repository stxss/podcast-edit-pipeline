"""Frame check for a short (or one beat of it) before it goes to the editor.

    python tq/shorts_qc.py <spec.json>          (run with gpu_python: needs numpy, Pillow, opencv-python)

The spec describes one exported range of the shorts sequence and what sits on it:
{
  "video": "<export of the range>",            # any size with the sequence's aspect
  "t0": 249.333,                                 # timeline time of the export's first frame
  "sequence_size": [2160, 3840],                 # read from Premiere, never assumed
  "fps": 30,
  "holds": [{"from": 249.4, "to": 254.0, "who": "lane"}],   # ranges where a face must sit on the thirds
  "overlays": [{"path": "...mov", "start": 254.333, "in": 0, "scale": 200, "pos": [0.5, 0.5],
                "kind": "graphic" | "fx", "name": "card"}],  # clips above the picture, Motion values as in Premiere
  "words": "<json: [[word, start, end], ...]>",  # timeline times, or source times plus "segments"
  "segments": [[tl_start, tl_end, src_start], ...],          # optional: maps source word times to the timeline
  "beats": [{"word": "nasdaq", "near": 256.6, "overlay": "card", "what": "card in"}],
  "graphic_ranges": [[254.3, 258.6]],            # where the still-check applies (default: whole range)
  "rules": {...}                                 # optional overrides of RULES below
}
Writes <spec>.qc.json and <spec>.qc.jpg (flagged frames with the thirds line, mouth box and safe bands drawn).
Exit code 1 when a check fails.
"""
import json, os, subprocess, sys, urllib.request
import numpy as np

RULES = {
    "eye_line": 1 / 3, "eye_tol": 0.05,        # eyes on the upper third, +- 5% of the height
    "face_min_w": 0.25,                         # face box at least 25% of the frame width on a hold
    "mouth_cover": 0.05,                        # max share of the mouth box under an opaque overlay
    "still_s": 4.0, "still_diff": 0.8,          # longest allowed stretch with no visible change
    "onset_frames": 2,                          # a graphic lands within 2 frames of its word
    "bands": {"top": [0, 0, 1, 0.07], "bottom": [0, 0.80, 1, 1], "right": [0.88, 0.40, 1, 0.80]},
    "band_share": 0.005,
    "sample_fps": 5,
}
MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "tools", "models", "face_detection_yunet_2023mar.onnx")


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out); s = d["streams"][0]; n, m = s["r_frame_rate"].split("/")
    return s["width"], s["height"], float(n) / float(m), float(d["format"]["duration"])


def frames(path, w, h, fps, ss=0.0, t=None, pix="rgb24"):
    """Decoded frames as numpy arrays (h, w, c) at fps, from ss for t seconds."""
    ch = 4 if pix == "rgba" else (1 if pix == "gray" else 3)
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{ss:.4f}"] + (["-t", f"{t:.4f}"] if t else []) + \
          ["-i", path, "-vf", f"fps={fps},scale={w}:{h}:flags=area,format={pix}", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (w * h * ch)
    return np.frombuffer(raw[:n * w * h * ch], np.uint8).reshape(n, h, w, ch)


def load_words(spec, base):
    p = spec.get("words")
    if not p: return []
    ws = json.load(open(os.path.join(base, p), encoding="utf-8"))
    ws = [(w[0], float(w[1]), float(w[2])) if isinstance(w, list) else (w["w"], float(w["s"]), float(w["e"])) for w in ws]
    segs = spec.get("segments")
    if not segs: return ws
    out = []
    for w, s, e in ws:
        for a, b, src in segs:
            if src <= s < src + (b - a):
                out.append((w, a + s - src, a + e - src)); break
    return out


def overlay_canvas(ov, seq, vw, vh, fps, t0, dur):
    """Alpha of one overlay on the export's frame grid: list of (time, alpha[h,w] float 0..1) at fps."""
    ow, oh, ofps, odur = probe(ov["path"])
    k = vw / seq[0]                                   # sequence px -> export px
    sc = ov.get("scale", 100) / 100.0
    pw, ph = max(1, round(ow * sc * k)), max(1, round(oh * sc * k))
    cx, cy = ov.get("pos", [0.5, 0.5]); cx *= vw; cy *= vh
    x0, y0 = round(cx - pw / 2), round(cy - ph / 2)
    a = max(t0, ov["start"]); b = min(t0 + dur, ov["start"] + odur - ov.get("in", 0))
    if b <= a: return []
    fr = frames(ov["path"], pw, ph, fps, ss=ov.get("in", 0) + a - ov["start"], t=b - a, pix="rgba")
    out = []
    for i, f in enumerate(fr):
        can = np.zeros((vh, vw), np.float32)
        sx0, sy0, sx1, sy1 = max(0, -x0), max(0, -y0), min(pw, vw - x0), min(ph, vh - y0)
        if sx1 > sx0 and sy1 > sy0:
            can[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] = f[sy0:sy1, sx0:sx1, 3] / 255.0
        out.append((a + i / fps, can))
    return out


def onset(ov, near, win=0.6):
    """Time of the first visible change in an overlay's alpha near `near` (timeline), at the overlay's own fps."""
    ow, oh, ofps, odur = probe(ov["path"])
    a = max(ov["start"], near - win); local = ov.get("in", 0) + a - ov["start"]
    fr = frames(ov["path"], 96, max(1, round(96 * oh / ow)), ofps, ss=local, t=2 * win, pix="rgba")
    if not len(fr): return None
    f = fr.astype(np.float32); pm = f[..., :3] * (f[..., 3:] / 255.0)   # colour over alpha: catches changes on opaque cards too
    d = np.abs(np.diff(np.concatenate([pm, f[..., 3:]], axis=-1), axis=0)).mean(axis=(1, 2, 3))
    # a one-frame step (paper-edge boil at 4 fps) is not an onset: level it to its neighbours,
    # so it neither counts as the change nor raises the threshold above a thin marker being drawn
    nb = np.maximum(np.r_[0, d[:-1]], np.r_[d[1:], 0])
    d = np.where(d > 4 * nb, nb, d)
    hit = np.nonzero(d > max(0.008, 0.15 * d.max()))[0]   # small graphics on a still overlay: first frame that changes
    return None if not len(hit) else a + (hit[0] + 1) / ofps


def main(spec_path):
    import cv2
    from PIL import Image, ImageDraw
    base = os.path.dirname(os.path.abspath(spec_path))
    spec = json.load(open(spec_path, encoding="utf-8"))
    R = dict(RULES); R.update(spec.get("rules", {}))
    if not os.path.exists(MODEL):
        os.makedirs(os.path.dirname(MODEL), exist_ok=True); urllib.request.urlretrieve(MODEL_URL, MODEL)
    vid = os.path.join(base, spec["video"]); vw, vh, vfps, vdur = probe(vid)
    seq = spec["sequence_size"]; t0 = spec["t0"]; fps = R["sample_fps"]
    fails, warns, flagged = [], [], []

    # 0. sizes: the export must have the sequence's aspect, or every position below is wrong
    if abs(vw / vh - seq[0] / seq[1]) > 0.002:
        fails.append(f"export {vw}x{vh} does not match the sequence aspect {seq[0]}x{seq[1]}")
    if spec.get("expect_duration") and abs(vdur - spec["expect_duration"]) > 0.1:
        fails.append(f"export is {vdur:.2f}s, the spec range is {spec['expect_duration']}s (in/out not set?)")
    if seq != [2160, 3840] and spec.get("expect_size", [2160, 3840]) != seq:
        warns.append(f"sequence is {seq}, rules assume 2160x3840")

    pic = frames(vid, vw, vh, fps)
    times = [t0 + i / fps for i in range(len(pic))]
    ovs = spec.get("overlays", [])
    for ov in ovs: ov["path"] = os.path.join(base, ov["path"])
    alpha = {}
    for ov in ovs:
        alpha[ov.get("name", ov["path"])] = {round(t, 3): a for t, a in overlay_canvas(ov, seq, vw, vh, fps, t0, vdur)}

    def cover_at(t, kinds=("graphic", "fx")):
        acc = np.zeros((vh, vw), np.float32)
        for ov in ovs:
            if ov.get("kind", "graphic") not in kinds: continue
            a = alpha[ov.get("name", ov["path"])].get(round(t, 3))
            if a is not None: acc = np.maximum(acc, a)
        return acc

    dw = 540; ds = dw / vw; dh = round(vh * ds)            # YuNet misses faces that fill a 4K frame: detect small
    det = cv2.FaceDetectorYN.create(MODEL, "", (dw, dh), 0.6)
    rows = []
    for t, f in zip(times, pic):
        bgr = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), (dw, dh), interpolation=cv2.INTER_AREA)
        _, faces = det.detect(bgr)
        face = None if faces is None else max(faces, key=lambda r: r[2] * r[3])[:14] / ds
        hold = next((h for h in spec.get("holds", []) if h["from"] <= t <= h["to"]), None)
        row = {"t": round(t, 3), "hold": hold["who"] if hold else None, "issues": []}
        cov = cover_at(t)
        if face is not None:
            x, y, w, h = face[:4]; ey = (face[5] + face[7]) / 2 / vh
            row.update(eye_y=round(float(ey), 3), face_w=round(float(w / vw), 3))
            mx0, mx1 = sorted([face[10], face[12]]); my = (face[11] + face[13]) / 2; mw = (mx1 - mx0) * 1.5 + 4
            box = [int(max(0, (mx0 + mx1) / 2 - mw / 2)), int(max(0, my - mw * 0.35)),
                   int(min(vw, (mx0 + mx1) / 2 + mw / 2)), int(min(vh, my + mw * 0.35))]
            row["mouth_box"] = box
            share = float((cov[box[1]:box[3], box[0]:box[2]] > 0.5).mean()) if box[2] > box[0] and box[3] > box[1] else 0
            row["mouth_covered"] = round(share, 3)
            if share > R["mouth_cover"]: row["issues"].append(f"mouth {share:.0%} covered")
            if hold:
                if abs(ey - R["eye_line"]) > R["eye_tol"]:
                    row["issues"].append(f"eyes at {ey:.3f} of height, want {R['eye_line']:.3f}+-{R['eye_tol']}")
                if w / vw < R["face_min_w"]:
                    row["issues"].append(f"face {w / vw:.0%} of width, want >= {R['face_min_w']:.0%}")
        elif hold:
            row["issues"].append("no face found on a hold")
        g = cover_at(t, ("graphic",))
        for name, (bx0, by0, bx1, by1) in R["bands"].items():
            s = float((g[int(by0 * vh):int(by1 * vh), int(bx0 * vw):int(bx1 * vw)] > 0.5).mean())
            if s > R["band_share"]: row["issues"].append(f"graphic in the {name} safe band ({s:.1%})")
        rows.append(row)
        if row["issues"]: flagged.append((t, f, row))

    # stills inside graphic ranges
    gr = spec.get("graphic_ranges") or [[t0, t0 + vdur]]
    small = frames(vid, 108, 192, 10, pix="gray")[..., 0].astype(np.float32)
    d = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2)); run = best = 0; best_t = None
    for i, x in enumerate(d):
        t = t0 + (i + 1) / 10
        if any(a <= t <= b for a, b in gr) and x < R["still_diff"]:
            run += 0.1
            if run > best: best, best_t = run, t
        else: run = 0
    if best > R["still_s"]: fails.append(f"nothing changes for {best:.1f}s (ending {best_t:.2f}); limit {R['still_s']}s")

    # timing map: each beat's overlay change against its word
    words = load_words(spec, base); tmap = []
    for b in spec.get("beats", []):
        cand = [w for w in words if w[0].lower().strip(".,?!") == b["word"].lower()]
        if not cand: fails.append(f"beat word '{b['word']}' not in the words"); continue
        w = min(cand, key=lambda w: abs(w[1] - b["near"]))
        ov = next((o for o in ovs if o.get("name") == b.get("overlay")), None)
        got = onset(ov, b["near"], b.get("win", 0.6)) if ov else b.get("t")
        rec = {"what": b.get("what", ""), "word": w[0], "word_start": round(w[1], 3),
               "onset": None if got is None else round(got, 3)}
        if got is None: rec["issue"] = "no visible change found"; fails.append(f"{b['word']}: no visible change near {b['near']}")
        else:
            off = (got - w[1]) * spec.get("fps", 30); rec["frames_off"] = round(off, 1)
            if abs(off) > R["onset_frames"]:
                rec["issue"] = f"{off:+.1f} frames from the word"; fails.append(f"{b.get('what', b['word'])}: {off:+.1f} frames from '{w[0]}'")
        tmap.append(rec)

    holds_bad = [r for r in rows if r["issues"]]
    for r in holds_bad: fails.append(f"{r['t']:.2f}: " + "; ".join(r["issues"]))
    report = {"ok": not fails, "fails": fails, "warns": warns, "timing_map": tmap, "samples": rows,
              "export": [vw, vh, round(vfps, 3), round(vdur, 3)], "sequence_size": seq}
    stem = os.path.splitext(spec_path)[0]
    json.dump(report, open(stem + ".qc.json", "w", encoding="utf-8"), indent=1)

    # sheet of flagged frames (max 12), thirds line, mouth box, safe bands
    if flagged:
        pick = flagged[:: max(1, len(flagged) // 12)][:12]; tw = 270; th = round(tw * vh / vw)
        sheet = Image.new("RGB", (tw * len(pick), th + 40), "black"); dr = ImageDraw.Draw(sheet)
        for i, (t, f, row) in enumerate(pick):
            im = Image.fromarray(f); di = ImageDraw.Draw(im)
            di.line([(0, R["eye_line"] * vh), (vw, R["eye_line"] * vh)], fill=(0, 255, 255), width=4)
            for bx0, by0, bx1, by1 in R["bands"].values():
                di.rectangle([bx0 * vw, by0 * vh, bx1 * vw, by1 * vh], outline=(255, 160, 0), width=3)
            if "mouth_box" in row: di.rectangle(row["mouth_box"], outline=(255, 0, 0), width=5)
            sheet.paste(im.resize((tw, th)), (i * tw, 0))
            dr.text((i * tw + 4, th + 4), f"{t:.2f}", fill="yellow"); dr.text((i * tw + 4, th + 20), row["issues"][0][:40], fill="white")
        sheet.save(stem + ".qc.jpg", quality=88)

    print(("OK" if not fails else "FAIL") + f"  {len(rows)} samples, {len(flagged)} flagged")
    for x in fails[:40]: print("  FAIL", x)
    for x in warns: print("  warn", x)
    for r in tmap: print(f"  beat {r['what'] or r['word']:<22} word {r['word_start']}  onset {r['onset']}  {r.get('frames_off', '')}f {r.get('issue', '')}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
