# Mutation check: plant one deliberate bug at a time in tq/ and confirm the test suite fails. A mutant that survives
# means the tests have a blind spot.   python tests/mutants.py      (restores every file; needs a clean tq/)
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
M = [  # (file, original text, mutated text, what it breaks)
 ("tq/build_edl.py", 'ADD_MUTES+=[(u["a"],u["b"],u["spk"]) for u in REVIEW.get("user_cuts",[]) if u.get("decision")=="mute"]', 'ADD_MUTES+=[]', "drawn mutes ignored (old bug)"),
 ("tq/build_edl.py", "    for a,b,_,_ in PINNED: keepf[int(round(a*FPS)):int(round(b*FPS))]=False\n", "", "hand cuts not exact (old bug)"),
 ("tq/build_edl.py", "min(idx(SHOW_END),N)", "idx(SHOW_END)", "crash on a short recording (old bug)"),
 ("tq/build_edl.py", "c0,c1=max(a-sh,0),min(b-sh,nfr)", "c0,c1=max(a-sh+1,0),min(b-sh,nfr)", "pitch features one frame off"),
 ("tq/make_plan.py", 'clips.append(dict(t=TRK["audio"][s],item=key,i=a+OFF[key],d=b-a,s=tl(a),dis=False))', 'clips.append(dict(t=TRK["audio"][s],item=key,i=a+OFF[key]+1,d=b-a,s=tl(a),dis=False))', "audio one frame out of sync"),
 ("tq/make_plan.py", 'dis=layout!=s))', 'dis=layout==s))', "solo layout inverted"),
 ("tq/make_plan.py", "switches=[r[0] for p_,r in zip(runs,runs[1:]) if r[0]==p_[1] and r[2]!=p_[2]]", "switches=[r[0] for p_,r in zip(runs,runs[1:]) if r[0]==p_[1]]", "transition where the layout doesn't change"),
 ("tq/vadlib.py", "        if c-b<n: v[b:c]=True", "        if c-b<=n: v[b:c]=True", "gap closing off by one"),
 ("tq/truth.py", "            cur = max(cur, d)", "            cur = d", "interval difference"),
 ("tq/detect.py", "            if y - x >= 0.06: out.append([round(x, 3), round(y, 3)] + c[2:])", "            if y - x >= 0.06: out.append([round(c[0], 3), round(c[1], 3)] + c[2:])", "candidates not clipped to kept picture"),
]
killed = 0
for f, a, b, what in M:
    p = os.path.join(ROOT, f); src = open(p, encoding="utf-8", newline="").read()
    if src.count(a) != 1: print(f"SKIP  {what}: pattern found {src.count(a)} times in {f}"); continue
    open(p, "w", encoding="utf-8", newline="").write(src.replace(a, b))
    try: r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-x", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, TQ_FUZZ="25"))
    finally: open(p, "w", encoding="utf-8", newline="").write(src)
    dead = r.returncode != 0; killed += dead
    tail = [l for l in r.stdout.splitlines() if l.startswith("FAILED") or "Error" in l][:1]
    print(("caught" if dead else "SURVIVED") + f"  {what}" + (f"   <- {tail[0][:110]}" if tail else ""))
print(f"{killed}/{len(M)} planted bugs caught")
