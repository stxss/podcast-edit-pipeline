# Learn from the editor's review decisions (every episode's <work>/review.json) and change what the review panel asks.
#
# Usage: python tq/learn_review.py [--write] [--show <show_dir>]
#
# Every saved decision says what the pipeline proposed (its default) and what the editor chose. They are grouped into
# buckets (group, kind, default: e.g. "det fragment, offered unticked") and two rules are tried per bucket:
#   quiet  the editor (almost) never changes this bucket: the Listen tab stops asking about it. The default stays, so
#          the edit does not change; the items are still in the Cuts tab.
#   flip   the editor (almost) always reverses this bucket's default: the panel offers the other choice by default.
# A rule is adopted only if it passes a held-out test: learned on all episodes but one, it must also hold on the one
# left out, for every episode in turn (leave-one-episode-out). One episode alone never makes a rule.
# Where review.json has "seen" marks (items the editor actually visited; saved by the panel since 2026-12-02), only
# seen items count, so "never changed" means "looked and kept", not "never looked at".
#
# Edge edits (the editor moving a cut's start / end) are reported per kind, not turned into a rule: on one episode they ran
# from -1.4 s to +2.4 s, no single offset fits.
#
# --write: puts the adopted rules into show.json "review" {"quiet": [...], "flip": [...], "learned_at", "episodes"},
# replaces the "Learned from review decisions" section of SHOW.md, and appends the table to learnings.md.
# Without it nothing is written. tq/review.py reads show.json "review" when it builds the panel.
import json, os, sys, glob, argparse, datetime, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tqconfig, learn

QUIET_MAX = 0.05      # at most this share of a bucket reversed by the editor, in training AND in the held-out episode
FLIP_MIN = 0.80       # at least this share reversed, in training AND in the held-out episode
MIN_N = 10            # items a bucket needs in the training episodes (and 3 in the held-out one)
MIN_HELD = 3


def episodes(show_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(show_dir, "episodes", "*.json"))):
        try: cfg = tqconfig.load(p)
        except SystemExit: continue
        d = learn.episode_data(show_dir, os.path.splitext(os.path.basename(p))[0], cfg)   # shared copy in the show profile
        rp = os.path.join(d or "", "review.json")
        if not d or not os.path.exists(rp): continue
        R = json.load(open(rp, encoding="utf-8"))
        seen = set(R.get("seen") or [])
        rows = []
        for iid, d in R.get("decisions", {}).items():
            if d.get("group") in (None, "user") or d.get("kind") == "review": continue   # "review" = an earlier review applied
            if seen and iid not in seen: continue
            rows.append(d)
        out.append({"ep": cfg.get("episode") or os.path.splitext(os.path.basename(p))[0], "rows": rows, "seen": bool(seen),
                    "user_cuts": len(R.get("user_cuts", [])), "saved_at": R.get("saved_at")})
    return out


def key(d): return (d["group"], d["kind"], d.get("default0", d["default"]))   # default0 = before a learned flip
def reversed_(d): return d["action"] != d.get("default0", d["default"])


def tally(eps):
    T = {}
    for e in eps:
        for d in e["rows"]:
            t = T.setdefault(key(d), {"n": 0, "rev": 0, "edited": 0, "da": [], "db": [], "per_ep": {}})
            t["n"] += 1; t["rev"] += reversed_(d)
            pe = t["per_ep"].setdefault(e["ep"], [0, 0]); pe[0] += 1; pe[1] += reversed_(d)
            if d.get("a2") is not None:
                t["edited"] += 1; t["da"].append(d["a2"] - d["a"]); t["db"].append(d["b2"] - d["b"])
    return T


def rule_for(n, rev):
    if n < MIN_N: return None
    r = rev / n
    return "quiet" if r <= QUIET_MAX else "flip" if r >= FLIP_MIN else None


def held_out(eps):
    """{bucket: (rule, [per held-out episode: (ep, n, rev, ok)])} for buckets whose rule holds in every held-out episode"""
    if len(eps) < 2: return {}
    T = tally(eps); out = {}
    for k in T:
        tests, rule0 = [], None
        for e in eps:
            train = tally([x for x in eps if x is not e]).get(k)
            held = tally([e]).get(k)
            if not train or not held or held["n"] < MIN_HELD: continue
            rule = rule_for(train["n"], train["rev"])
            if rule is None or (rule0 and rule != rule0): tests = None; break
            rule0 = rule; r = held["rev"] / held["n"]
            ok = r <= QUIET_MAX if rule == "quiet" else r >= FLIP_MIN
            tests.append((e["ep"], held["n"], held["rev"], ok))
        if tests and len(tests) >= 2 and all(t[3] for t in tests): out[k] = (rule0, tests)
    return out


def name(k):
    g, kind, dflt = k
    offered = {"cut": "pre-ticked", "mute": "pre-ticked", "keep": "offered unticked"}[dflt] if g != "edl" else ("in the edit" if dflt == "cut" else "undone by default")
    return f"{g} {kind}, {offered}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); ap.add_argument("--show")
    a = ap.parse_args()
    sd = a.show or tqconfig.show_dir()
    eps = episodes(sd)
    if not eps: sys.exit("no episode has a review.json yet")
    T = tally(eps); H = held_out(eps)
    lines = [f"Episodes with review decisions: " + ", ".join(f"{e['ep']} ({len(e['rows'])}{', seen marks' if e['seen'] else ', no seen marks: unchanged may mean not looked at'})" for e in eps), ""]
    lines.append("| bucket | n | reversed | per episode (n / reversed) | edges moved | median start / end shift | rule (held-out) |")
    lines.append("|---|---|---|---|---|---|---|")
    for k in sorted(T, key=lambda k: -T[k]["n"]):
        t = T[k]
        sh = f"{st.median(t['da']):+.2f} / {st.median(t['db']):+.2f} s" if t["da"] else ""
        pe = ", ".join(f"{ep} {v[0]}/{v[1]}" for ep, v in sorted(t["per_ep"].items()))
        r = H.get(k); rule = f"**{r[0]}**" if r else ""
        lines.append(f"| {name(k)} | {t['n']} | {t['rev']} ({100 * t['rev'] / t['n']:.0f}%) | {pe} | {t['edited']} | {sh} | {rule} |")
    rep = "\n".join(lines); print(rep)
    quiet = [dict(zip(("group", "kind", "default"), k)) for k, (r, _) in H.items() if r == "quiet"]
    flip = [dict(zip(("group", "kind", "default"), k)) for k, (r, _) in H.items() if r == "flip"]
    print(f"\nadopted: quiet {len(quiet)}, flip {len(flip)}" + ("" if a.write else "   (dry run: --write to apply)"))
    if not a.write: return
    today = datetime.date.today().isoformat()
    sp = os.path.join(sd, "show.json"); S = json.load(open(sp, encoding="utf-8"))
    S["review"] = {"quiet": quiet, "flip": flip, "learned_at": today, "episodes": [e["ep"] for e in eps],
                   "_note": "written by tq/learn_review.py: quiet = the Listen tab does not stop there (default unchanged); flip = the panel's default is the other choice"}
    json.dump(S, open(sp, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False); open(sp, "a", encoding="utf-8", newline="\n").write("\n")
    # SHOW.md: one section, replaced on every run
    md = os.path.join(sd, "SHOW.md"); txt = open(md, encoding="utf-8").read() if os.path.exists(md) else ""
    head = "## Learned from review decisions"
    sec = [head, f"Written by `tq/learn_review.py` on {today} from {', '.join(e['ep'] for e in eps)}; rerun it after every review. "
           "A rule needs at least two episodes and must hold on each one left out.", ""]
    for k, (r, tests) in sorted(H.items()):
        ev = "; ".join(f"{ep}: {rv} of {n} reversed" for ep, n, rv, _ in tests)
        sec.append(f"- {'Do not ask about' if r == 'quiet' else 'Default flipped for'} {name(k)} ({ev}).")
    if not H: sec.append("- No rule passed the held-out test yet.")
    big = [(k, t) for k, t in T.items() if t["edited"] >= 5]
    for k, t in big:
        sec.append(f"- Observed, not a rule: {name(k)}: the editor moved the edges of {t['edited']} of {t['n']}, median start "
                   f"{st.median(t['da']):+.2f} s, end {st.median(t['db']):+.2f} s (range {min(t['da']):+.1f}..{max(t['da']):+.1f} / "
                   f"{min(t['db']):+.1f}..{max(t['db']):+.1f} s)" + (": mostly widened, taking more around it." if st.median(t['da']) <= 0 <= st.median(t['db']) else "."))
    sec = "\n".join(sec) + "\n"
    if head in txt:
        i = txt.index(head); j = txt.find("\n## ", i + len(head)); txt = txt[:i] + sec + (txt[j + 1:] if j >= 0 else "")
    else: txt = txt.rstrip("\n") + "\n\n" + sec
    open(md, "w", encoding="utf-8", newline="\n").write(txt)
    lp = os.path.join(sd, "learnings.md")
    lt = open(lp, encoding="utf-8").read() if os.path.exists(lp) else ""
    h = f"\n### Review decisions learned ({today}, tq/learn_review.py)\n"
    if h in lt: lt = lt[:lt.index(h)]   # rerun on the same day: replace that day's table (always the last section written)
    open(lp, "w", encoding="utf-8", newline="\n").write(lt + f"{h}\n{rep}\n")
    print(f"wrote {sp} (review), {md}, {lp}")


if __name__ == "__main__":
    main()
