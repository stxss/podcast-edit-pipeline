# What the editor did with what the pipeline proposed, across every episode, so the next episode starts from it.
#
# Usage: python tq/learn.py [--write] [--show <show_dir>]
#
# Reads, per episode found in <show_dir>/episodes/*.json (and the editor's own EP02-EP05 cuts in history_stats_*.json):
#   compare_rows_*.json  (tq/compare_editor.py: what he cut after our edit, what he put back), by class and seconds
#   review.json          (his review-panel decisions; the bucket rules themselves are tq/learn_review.py's job)
#   editorial.json / plan.json vs the episode config's cold_open (which of our cold-open options he shipped)
# and prints:
#   1. the gap per episode: seconds he still removed per hour of our cut, by class, and whether it is shrinking
#   2. classes he cuts on EVERY compared episode (a detector or rule should catch these) -> proposals
#   3. his longest content cuts per episode, as text (what the editorial pass should have proposed)
#   4. what he restored (cuts we made that he undid)
# Inputs are shared through the show profile (git): every run copies each episode's inputs it can see on this machine
# (compare_rows, review.json, editorial.json, our cut length) into <show_dir>/learned/data/<EP>/ and reads ONLY from
# there, so every machine with the same show profile commit gives the same report, whichever machine edited an episode.
# Nothing is changed in show.json or any threshold: the output is proposals for a human (or Claude, with the editor's
# yes) to adopt. --write puts the report under <show_dir>/learned/ and replaces the "Learned automatically" section of
# <show_dir>/DECISIONS.md (the file every session reads first) with the summary, and writes <show_dir>/learned.json.
import json, os, sys, glob, argparse, datetime, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tqconfig

MARK = "<!-- learn.py writes below this line; do not edit by hand -->"


def episodes(sd):
    out = []
    for p in sorted(glob.glob(os.path.join(sd, "episodes", "*.json"))):
        try:
            cfg = tqconfig.load(p)
        except Exception as e:                      # a half-made config must not stop the report
            print(f"  skip {os.path.basename(p)}: {e}", file=sys.stderr); continue
        out.append((os.path.splitext(os.path.basename(p))[0], cfg))
    return out


def jload(p):
    try:
        with open(p, encoding="utf-8") as f: return json.load(f)
    except (OSError, ValueError): return None


DATA_FILES = ("review.json", "editorial.json")


def episode_data(sd, name, cfg):
    """<show_dir>/learned/data/<name>/, refreshed from this machine's work dir when it has the episode."""
    d = os.path.join(sd, "learned", "data", name)
    work = cfg.get("work")
    if not work or not os.path.isdir(work):         # older episodes may live beside the show dir (the share)
        alt = os.path.join(os.path.dirname(sd), name, "_work")
        work = alt if os.path.isdir(alt) else None
    if work:
        put = {}
        rows = compare(work)
        if rows: put["compare_rows.json"] = rows
        for f in DATA_FILES:
            j = jload(os.path.join(work, f))
            if j is not None: put[f] = j
        m = ourcut_minutes(work)
        if m: put["meta.json"] = {"ours_min": round(m, 4)}
        if put:
            os.makedirs(d, exist_ok=True)
            for f, j in put.items():
                txt = json.dumps(j, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
                fp = os.path.join(d, f)
                old = open(fp, encoding="utf-8", newline="").read() if os.path.exists(fp) else None
                if old != txt: open(fp, "w", encoding="utf-8", newline="\n").write(txt)
    return d if os.path.isdir(d) else None


def compare(work):
    rows = None
    for tag in ("small", "config", "large", "verbatim"):
        rows = jload(os.path.join(work, f"compare_rows_{tag}.json"))
        if rows: break
    return rows


def ourcut_minutes(work):
    e = jload(os.path.join(work, "edl.placed.json")) or jload(os.path.join(work, "edl.json"))
    if not e or "segments" not in e: return None
    fps = e.get("fps", 30)
    return sum(b - a for a, b in e["segments"]) / fps / 60


def cold_open(name, cfg, work):
    ed = jload(os.path.join(work, "editorial.json")) or {}
    opts = ed.get("cold_open_options") or cfg.get("cold_open_options") or []
    co = cfg.get("cold_open") or {}
    return {"options": len(opts), "shipped": co.get("label") or co.get("note") or ("set" if co else None),
            "dur": co.get("duration") or co.get("dur")}


def content_kind(text):
    """What a content cut he made looks like, from its words ("L:so L:I - T:yeah")."""
    toks = [t.split(":", 1) for t in text.split() if ":" in t]
    words = [w.lower().strip(",.?!") for _, w in toks]
    spk = {s for s, _ in toks}
    if any(w in ("-", "...") or w.endswith("-") for _, w in toks): return "trails off (-)"
    if any(a and a == b for a, b in zip(words, words[1:])) or any(words[i:i+2] == words[i+2:i+4] and words[i] for i in range(len(words) - 3)):
        return "repeats itself (restart)"
    if len(spk) > 1: return "crosstalk / both talking"
    if len(words) <= 3: return "1-3 words (fragment)"
    return "whole phrase (editorial)"


def analyse(sd):
    eps = []
    for name, cfg in episodes(sd):
        d = episode_data(sd, name, cfg)
        if not d: continue
        rows = jload(os.path.join(d, "compare_rows.json"))
        rv = jload(os.path.join(d, "review.json"))
        mins = (jload(os.path.join(d, "meta.json")) or {}).get("ours_min") or ((cfg.get("editor_truth") or {}).get("ours_min"))
        ep = {"ep": name, "compared": bool(rows), "minutes": mins, "cold_open": cold_open(name, cfg, d)}
        if rv:
            dec = rv.get("decisions") or rv.get("items") or {}
            n = len(dec) if hasattr(dec, "__len__") else 0
            ep["review"] = {"decisions": n}
        if rows:
            cut = collections.defaultdict(lambda: [0, 0.0]); back = collections.defaultdict(lambda: [0, 0.0])
            for r in rows:
                d = cut if r["kind"] == "his_cut" else back
                d[r["cls"]][0] += 1; d[r["cls"]][1] += r["dur"]
            ep["cut"] = {k: [v[0], round(v[1], 1)] for k, v in cut.items()}
            ep["restored"] = {k: [v[0], round(v[1], 1)] for k, v in back.items()}
            ep["cut_s"] = round(sum(v[1] for v in cut.values()), 1)
            ep["restored_s"] = round(sum(v[1] for v in back.values()), 1)
            ep["content_kinds"] = dict(collections.Counter(content_kind(r["text"]) for r in rows
                                                           if r["kind"] == "his_cut" and r["cls"] == "content"))
            ep["content_cuts"] = sorted(([r["dur"], r["a"], r["text"]] for r in rows
                                         if r["kind"] == "his_cut" and r["cls"] == "content"), reverse=True)[:10]
            ep["restores"] = sorted(([r["dur"], r["a"], r["cls"], r["text"]] for r in rows if r["kind"] == "his_restore"),
                                    reverse=True)[:8]
        eps.append(ep)
    hist = {}
    for p in glob.glob(os.path.join(sd, "history_stats_*.json")):
        for k, v in (jload(p) or {}).items():
            if not k.endswith("_long"): hist[k] = v
    return eps, hist


def per_hour(ep, s):
    return round(s / (ep["minutes"] / 60), 1) if ep.get("minutes") else None


def report(eps, hist):
    L = [f"# What the editor changed, all episodes ({datetime.date.today().isoformat()}, tq/learn.py)", ""]
    if hist:
        L += ["## His own edits before the pipeline (EP02-EP05, raw recording vs his final timeline)", "",
              "| ep | recorded min | kept min | removed % | cuts / min | fillers kept % | tail after last word p50 | head before first word p50 | pause at a cut p50 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k in sorted(hist):
            h = hist[k]; q = lambda x: (h.get(x) or [None] * 5)[2]
            L.append(f"| {k} | {h.get('span_min')} | {h.get('kept_min')} | {h.get('removed_pct')} | {h.get('cuts_per_min')} | "
                     f"{h.get('fillers_kept_pct')} | {q('tail_after_last_word_p10_25_50_75_90')} | {q('head_before_first_word')} | {q('pause_at_cut')} |")
        L.append("")
    comp = [e for e in eps if e["compared"]]
    classes = sorted({c for e in comp for c in e["cut"]})
    L += ["## The gap: what he still cut after our edit (compare_editor), seconds per hour of our cut", "",
          "Lower is better: this is the work we left for him. Restored = cuts of ours he undid.", "",
          "| ep | our cut min | he cut s (/h) | restored s | " + " | ".join(classes) + " |",
          "|---|---|---|---|" + "---|" * len(classes)]
    for e in comp:
        cells = [f"{e['cut'].get(c, [0, 0])[0]} / {e['cut'].get(c, [0, 0])[1]} s" for c in classes]
        L.append(f"| {e['ep']} | {round(e['minutes'], 1) if e.get('minutes') else '?'} | {e['cut_s']} ({per_hour(e, e['cut_s'])}) | "
                 f"{e['restored_s']} | " + " | ".join(cells) + " |")
    trend = [per_hour(e, e["cut_s"]) for e in comp if e.get("minutes")]
    if len(trend) >= 2:
        L += ["", f"Trend (s/h, oldest -> newest): {' -> '.join(map(str, trend))}: "
                  + ("shrinking: newest is the best yet" if trend[-1] <= min(trend) else
                     f"NOT steadily shrinking: newest {trend[-1]} vs best {min(trend)}, previous {trend[-2]}")]
    # proposals: a class he cut on every compared episode, with real time in it
    props = []
    for c in classes:
        per = [e["cut"].get(c, [0, 0]) for e in comp]
        if comp and all(n > 0 for n, _ in per) and sum(s for _, s in per) >= 10:
            props.append((c, per))
    L += ["", "## Proposals (he cut these on EVERY compared episode: a detector or rule should catch them first)", ""]
    for c, per in props:
        L.append(f"- **{c}**: " + ", ".join(f"{e['ep']} {n} / {s} s" for e, (n, s) in zip(comp, per))
                 + ". Look at the examples below, then tighten the detector or add a rule; adopt only with the editor's yes.")
    if not props: L.append("- none yet")
    kinds = sorted({k for e in comp for k in e.get("content_kinds", {})})
    if kinds:
        L += ["", "## What his content cuts are (count per episode)", "", "| kind | " + " | ".join(e["ep"] for e in comp) + " |",
              "|---|" + "---|" * len(comp)]
        for k in kinds:
            L.append(f"| {k} | " + " | ".join(str(e.get("content_kinds", {}).get(k, 0)) for e in comp) + " |")
    L += ["", "## His longest content cuts (what the editorial pass should have proposed)", ""]
    for e in comp:
        L.append(f"### {e['ep']}")
        for d, a, t in e["content_cuts"]:
            L.append(f"- {d} s at {int(a // 60)}:{int(a % 60):02d}: {t}")
        L.append("")
    L += ["## What he put back (cuts of ours he undid)", ""]
    for e in comp:
        if e["restores"]:
            L.append(f"- {e['ep']}: " + "; ".join(f"{d} s {c} at {int(a // 60)}:{int(a % 60):02d} ({t[:60]})" for d, a, c, t in e["restores"][:5]))
    nc = [e["ep"] for e in eps if not e["compared"]]
    L += ["", f"Not compared yet (no compare_rows: run tq/compare_editor.py after his pass): {', '.join(nc) or 'none'}", ""]
    return "\n".join(L), props


def summary(eps, props):
    comp = [e for e in eps if e["compared"]]
    S = [f"_Updated {datetime.date.today().isoformat()} from {len(comp)} compared episodes ({', '.join(e['ep'] for e in comp)}); "
         f"full report in learned/. Run `python tq/learn.py --write` after every editor pass._", ""]
    for e in comp:
        top = sorted(e["cut"].items(), key=lambda kv: -kv[1][1])[:3]
        S.append(f"- {e['ep']}: he still removed {e['cut_s']} s ({per_hour(e, e['cut_s'])} s/h), restored {e['restored_s']} s; "
                 "most: " + ", ".join(f"{k} {v[1]} s" for k, v in top))
    for c, per in props:
        S.append(f"- Every episode he cuts **{c}** we left in: catch it before he has to.")
    return "\n".join(S) + "\n"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); ap.add_argument("--show")
    a = ap.parse_args()
    sd = a.show or tqconfig.show_dir()
    eps, hist = analyse(sd)
    rep, props = report(eps, hist)
    print(rep)
    if not a.write: return
    os.makedirs(os.path.join(sd, "learned"), exist_ok=True)
    p = os.path.join(sd, "learned", f"report_{datetime.date.today().isoformat()}.md")
    open(p, "w", encoding="utf-8", newline="\n").write(rep)
    json.dump({"at": datetime.datetime.now().isoformat(timespec="seconds"), "episodes": eps, "proposals": [c for c, _ in props]},
              open(os.path.join(sd, "learned.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    dp = os.path.join(sd, "DECISIONS.md")
    if os.path.exists(dp):
        s = open(dp, encoding="utf-8").read()
        if MARK in s:
            s = s.split(MARK)[0] + MARK + "\n" + summary(eps, props)
            open(dp, "w", encoding="utf-8", newline="\n").write(s)
        else:
            print(f"(DECISIONS.md has no '{MARK}' line: summary not written there)", file=sys.stderr)
    print(f"\nwrote {p}, learned.json, DECISIONS.md section", file=sys.stderr)


if __name__ == "__main__":
    main()
