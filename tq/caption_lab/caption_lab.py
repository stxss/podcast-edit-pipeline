# Caption Lab: design a shorts caption style with a live preview on a real short, then build the HyperFrames overlay.
# Usage: python tq/caption_lab/caption_lab.py <short.json> [--port 8791]   -> open http://127.0.0.1:8791
# short.json (lives with the short, outside this repo):
#   {"title": "...", "words": "words.json", "video": "<preview mp4 WITHOUT captions>", "style": "<style.json>",
#    "out": "<HyperFrames project dir for the overlay>", "end": 61.87, "drop_from": 61.6,
#    "hide": [[a, b], ...]  (timeline seconds with no captions, e.g. while a card's speech bubble is up),
#    "width": 1080, "height": 1920,
#    "caption_edits": {"<first word index>": {"s": in, "e": out, "t": "typed text"}}  (written by the caption track: drag a
#      caption's edges, double-click it to change its text; "t": "" removes that caption)}
# Paths may be relative to short.json. The style file is shared by every short of the show; uploaded fonts and
# example clips go next to it (fonts/, examples/). Every change autosaves (style.json, previous kept as style.prev.json).
# "Build captions" runs build.mjs (same engine as the preview: captions.js) -> <out>/index.html; render it to a
# ProRes 4444 overlay with HyperFrames and place it above the cards.
# Only listens on 127.0.0.1.
import json, os, sys, re, argparse, subprocess, shutil, mimetypes
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote

HERE = os.path.dirname(os.path.abspath(__file__))

def load_short(p):
    d = os.path.dirname(os.path.abspath(p)); sh = json.load(open(p, encoding="utf-8"))
    for k in ("words", "video", "style", "out"):
        if sh.get(k): sh[k] = os.path.normpath(os.path.join(d, sh[k]))
    sh.setdefault("width", 1080); sh.setdefault("height", 1920)
    return sh

def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path): shutil.copyfile(path, path[:-5] + ".prev.json")
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f: json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)

SAFE_NAME = re.compile(r"^[\w.\- ()]+$")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"

def google_font_list(font_dir):
    """All Google Fonts families (name, category, popularity rank, weights), fetched once and cached next to the style."""
    import urllib.request
    cache = os.path.join(font_dir, "_google_fonts.json")
    if os.path.exists(cache): return json.load(open(cache, encoding="utf-8"))
    raw = urllib.request.urlopen(urllib.request.Request("https://fonts.google.com/metadata/fonts", headers={"User-Agent": UA}), timeout=30).read().decode("utf-8")
    meta = json.loads(raw[raw.index("{"):])["familyMetadataList"]
    out = []
    for m in meta:
        ws = sorted({int(k.rstrip("i")) for k in m.get("fonts", {}) if k.rstrip("i").isdigit()})
        ax = [a for a in m.get("axes", []) if a.get("tag") == "wght"]
        if ax: ws = sorted(set(ws) | {w for w in range(100, 1000, 100) if ax[0]["min"] <= w <= ax[0]["max"]})
        out.append({"family": m["family"], "category": m.get("category", ""), "pop": m.get("popularity", 9999), "weights": ws})
    out.sort(key=lambda x: x["pop"])
    os.makedirs(font_dir, exist_ok=True); json.dump(out, open(cache, "w", encoding="utf-8"))
    return out

def google_font_file(font_dir, family, weight):
    """Download the Latin woff2 of one Google Fonts family at one weight into font_dir (kept; reused next time)."""
    import urllib.request, urllib.parse
    name = f"{family}-{weight}.woff2"
    if not SAFE_NAME.match(name): raise ValueError("bad family name")
    font_dir = os.path.join(font_dir, "google"); dst = os.path.join(font_dir, name)
    if os.path.exists(dst): return "google/" + name
    q = urllib.parse.quote(family).replace("%20", "+")
    css = urllib.request.urlopen(urllib.request.Request(f"https://fonts.googleapis.com/css2?family={q}:wght@{weight}&display=swap",
                                                        headers={"User-Agent": UA}), timeout=30).read().decode("utf-8")
    blocks = re.findall(r"/\*\s*([\w-]+)\s*\*/\s*@font-face\s*{([^}]*)}", css)
    pick = next((b for tag, b in blocks if tag == "latin"), blocks[-1][1] if blocks else None)
    if pick is None:   # families with a single block and no subset comments
        m = re.search(r"@font-face\s*{([^}]*)}", css); pick = m.group(1) if m else ""
    url = re.search(r"url\((https://[^)]+)\)", pick).group(1)
    data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60).read()
    os.makedirs(font_dir, exist_ok=True)
    with open(dst + ".part", "wb") as f: f.write(data)
    os.replace(dst + ".part", dst)
    return "google/" + name

def make_handler(short_path):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def send(self, code, body, ctype="application/json", extra=None):
            if isinstance(body, (dict, list)): body = json.dumps(body).encode()
            elif isinstance(body, str): body = body.encode()
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items(): self.send_header(k, v)
            self.end_headers(); self.wfile.write(body)
        def file(self, path, ctype=None):
            if not os.path.isfile(path): return self.send(404, {"error": "not found"})
            size = os.path.getsize(path); ctype = ctype or mimetypes.guess_type(path)[0] or "application/octet-stream"
            rng = self.headers.get("Range"); a, b = 0, size - 1
            m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
            if m:
                if m.group(1): a = int(m.group(1)); b = int(m.group(2)) if m.group(2) else size - 1
                else: a = size - int(m.group(2))
                b = min(b, size - 1)
                self.send_response(206); self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            else: self.send_response(200)
            self.send_header("Content-Type", ctype); self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(b - a + 1)); self.end_headers()
            with open(path, "rb") as f:
                f.seek(a); left = b - a + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk: break
                    try: self.wfile.write(chunk)
                    except (ConnectionResetError, BrokenPipeError): return
                    left -= len(chunk)
        def style_dir(self): return os.path.dirname(load_short(short_path)["style"])
        def do_GET(self):
            u = urlparse(self.path); p = unquote(u.path); sh = load_short(short_path)
            if p == "/": return self.file(os.path.join(HERE, "lab.html"), "text/html; charset=utf-8")
            if p == "/captions.js": return self.file(os.path.join(HERE, "captions.js"), "text/javascript")
            if p == "/video": return self.file(sh["video"], "video/mp4")
            if p == "/api/state":
                words = json.load(open(sh["words"], encoding="utf-8"))
                style = json.load(open(sh["style"], encoding="utf-8")) if os.path.exists(sh["style"]) else {}
                sd = self.style_dir()
                ex = sorted(os.listdir(os.path.join(sd, "examples"))) if os.path.isdir(os.path.join(sd, "examples")) else []
                fd = os.path.join(sd, "fonts")
                fonts = sorted(f for f in os.listdir(fd) if os.path.isfile(os.path.join(fd, f)) and not f.startswith("_")) if os.path.isdir(fd) else []
                pub = {k: sh.get(k) for k in ("title", "end", "drop_from", "hide", "width", "height", "caption_edits")}
                pub["style_file"] = sh["style"]; pub["out"] = sh["out"]
                return self.send(200, {"short": pub, "words": words, "style": style, "examples": ex, "fonts": fonts})
            if p == "/api/presets":
                d = os.path.join(self.style_dir(), "presets")
                return self.send(200, sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else [])
            if p.startswith("/presets/"):
                n = p[len("/presets/"):]
                if not SAFE_NAME.match(n): return self.send(400, {"error": "bad name"})
                return self.file(os.path.join(self.style_dir(), "presets", n + ".json"), "application/json")
            if p == "/api/fontlist":
                try: return self.send(200, google_font_list(os.path.join(self.style_dir(), "fonts")))
                except Exception as e: return self.send(502, {"error": f"could not load the Google Fonts list: {e}"})
            for pre, sub in (("/fonts/", "fonts"), ("/examples/", "examples")):
                if p.startswith(pre):
                    n = p[len(pre):]; g = sub == "fonts" and n.startswith("google/")
                    if g: n = n[len("google/"):]
                    if not SAFE_NAME.match(n): return self.send(400, {"error": "bad name"})
                    return self.file(os.path.join(self.style_dir(), sub, "google" if g else "", n))
            return self.send(404, {"error": "not found"})
        def do_POST(self):
            u = urlparse(self.path); q = parse_qs(u.query); sh = load_short(short_path)
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if u.path == "/api/style":
                atomic_json(sh["style"], json.loads(body)); return self.send(200, {"ok": True})
            if u.path == "/api/edits":   # caption in/out dragged on the track -> short.json "caption_edits" (previous kept as short.prev.json)
                edits = json.loads(body)
                if not isinstance(edits, dict) or not all(isinstance(v, dict) and set(v) <= {"s", "e", "t"} and isinstance(v.get("t", ""), str) for v in edits.values()):
                    return self.send(400, {"error": "bad edits"})
                raw = json.load(open(short_path, encoding="utf-8"))
                clean = {k: {kk: (vv.strip() if kk == "t" else round(float(vv), 3)) for kk, vv in v.items()} for k, v in edits.items() if v and str(k).isdigit()}
                if clean: raw["caption_edits"] = clean
                else: raw.pop("caption_edits", None)
                atomic_json(short_path, raw); return self.send(200, {"ok": True, "n": len(edits)})
            if u.path == "/api/upload":
                kind = (q.get("kind") or [""])[0]; name = os.path.basename((q.get("name") or [""])[0])
                if kind not in ("fonts", "examples") or not SAFE_NAME.match(name): return self.send(400, {"error": "bad upload"})
                d = os.path.join(self.style_dir(), kind); os.makedirs(d, exist_ok=True)
                if os.path.exists(os.path.join(d, name)): return self.send(409, {"error": name + " already exists"})
                with open(os.path.join(d, name), "wb") as f: f.write(body)
                return self.send(200, {"ok": True, "name": name})
            if u.path == "/api/preset":   # save the current style as a named preset (never overwrites unless asked)
                name = (q.get("name") or [""])[0].strip(); over = (q.get("overwrite") or ["0"])[0] == "1"
                if not name or not SAFE_NAME.match(name): return self.send(400, {"error": "use letters, numbers, spaces, - _ . ( ) only"})
                dst = os.path.join(self.style_dir(), "presets", name + ".json")
                if name.lower() == "base" and os.path.exists(dst): return self.send(409, {"error": "protected"})   # Reset goes back to Base
                if os.path.exists(dst) and not over: return self.send(409, {"error": "exists"})
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst + ".part", "w", encoding="utf-8") as f: json.dump(json.loads(body), f, indent=2, ensure_ascii=False)
                os.replace(dst + ".part", dst); return self.send(200, {"ok": True, "name": name})
            if u.path == "/api/gfont":
                fam = (q.get("family") or [""])[0]; w = int((q.get("weight") or ["400"])[0])
                try: return self.send(200, {"ok": True, "name": google_font_file(os.path.join(self.style_dir(), "fonts"), fam, w)})
                except Exception as e: return self.send(502, {"ok": False, "error": str(e)})
            if u.path == "/api/build":
                r = subprocess.run(["node", os.path.join(HERE, "build.mjs"), short_path], capture_output=True, text=True)
                return self.send(200 if r.returncode == 0 else 500, {"ok": r.returncode == 0, "out": r.stdout.strip(), "err": r.stderr.strip()[-2000:]})
            return self.send(404, {"error": "not found"})
    return H

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("short"); ap.add_argument("--port", type=int, default=8791)
    a = ap.parse_args(); load_short(a.short)
    print(f"Caption Lab: http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(os.path.abspath(a.short))).serve_forever()
