# Creates <show>/episodes/<EP>.json for a new episode, plus its work folder.
# Usage: python tq/new_episode.py <EP> <raw file of speaker 1> <raw file of speaker 2> ... [--show <show dir>]
#   Raw files in speaker order of show.json. Defaults for the rest come from show.json "episode_defaults".
#   Paths inside media_root (local.json) are stored relative to it, so the config works on any machine.
import json,sys,os,argparse
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import tqconfig
ap=argparse.ArgumentParser(); ap.add_argument("episode"); ap.add_argument("raw",nargs="+"); ap.add_argument("--show",default=None)
a=ap.parse_args()
sd=a.show or tqconfig.show_dir()
if not sd: sys.exit("set show_dir in local.json or pass --show")
show=tqconfig.load_show(os.path.join(sd,"show.json")); ep=a.episode
S=[s["id"] for s in show["speakers"]]
if len(a.raw)!=len(S): sys.exit(f"need {len(S)} raw files, in this order: {', '.join(S)}")
mr=tqconfig.media_root(show.get("id"))
if not mr: sys.exit("set media_root in local.json first (copy local.example.json)")
def rel(p):
    p=os.path.abspath(os.path.expanduser(p))
    try: r=os.path.relpath(p,os.path.abspath(mr))
    except ValueError: r=".."            # other drive
    return (p if r.startswith("..") else r).replace("\\","/")
names=show.get("premiere",{}).get("item_names",{"V":"{episode} {Name} VIDEO","A":"{episode} {Name} AUDIO"})
c={"episode":ep,"work":show.get("work_pattern","{episode}/_work").format(episode=ep),
   "raw":{s:rel(p) for s,p in zip(S,a.raw)},
   "transcripts":{s:f"{s}_tr_aligned.json" for s in S},
   "transcripts_verbatim":{s:f"{s}_tr_aligned.json" for s in S},
   "transcripts_unaligned":{s:f"{s}_tr_whisper.json" for s in S},
   "sync":{"shift_s":{s:(0.0 if i==0 else None) for i,s in enumerate(S)},"offsets_frames":None,"note":"fill from the clap step"},
   "show":{"start":None,"end":None},"mic_threshold_db":{s:None for s in S},
   "manual_cuts":[],"cold_open_frames":[],"chapters":[],"shorts":[],
   "premiere":{"sequence":ep,"items":{s+k:names[k].format(episode=ep,Name=x.get("name",s),id=s) for x in show["speakers"] for s in [x["id"]] for k in ("V","A")}}}
for k,v in show.get("episode_defaults",{}).items(): c.setdefault(k,v)
dst=os.path.join(sd,"episodes",f"{ep}.json")
if os.path.exists(dst): sys.exit(f"{dst} exists - not overwriting")
os.makedirs(os.path.dirname(dst),exist_ok=True)
os.makedirs(tqconfig.resolve(c["work"],show.get("id")),exist_ok=True)
# one Premiere project per episode, copied from the show's template project (show.json premiere.project_template, a path
# relative to media_root): it holds the template nests/backgrounds and two empty sequences, "EPxx" and "EPxx Shorts".
tpl=show.get("premiere",{}).get("project_template")
if tpl:
    import shutil
    src=tqconfig.resolve(tpl,show.get("id")); prj=os.path.join(os.path.dirname(tqconfig.resolve(c["work"],show.get("id"))),f"{ep}.prproj")
    if not os.path.exists(src): print(f"WARNING project template not found: {src}")
    elif os.path.exists(prj): print(f"project exists, left alone: {prj}")
    else:
        shutil.copy2(src,prj); c["premiere"]["project"]=rel(prj)
        # every copy of the template shares the template's MZ.Project.GUID; with two episode projects open UXP then
        # cannot tell them apart (Project.open fails, tools hit whichever is active). Give the copy its own guid.
        import gzip,re,uuid
        raw=open(prj,"rb").read(); gz=raw[:2]==b"\x1f\x8b"
        xml=(gzip.decompress(raw) if gz else raw).decode("utf-8")
        new,n=re.subn(r"(<MZ\.Project\.GUID>)[0-9a-fA-F-]{36}(</MZ\.Project\.GUID>)",lambda m:m.group(1)+str(uuid.uuid4())+m.group(2),xml,count=1)
        if n: open(prj,"wb").write(gzip.compress(new.encode("utf-8")) if gz else new.encode("utf-8")); print("project guid renewed")
        else: print("WARNING no MZ.Project.GUID in the template copy: two open episode projects may collide in UXP")
        print(f"project: {prj}  (open it in Premiere, rename the sequences EPxx -> {ep} and EPxx Shorts -> {ep} Shorts, bins EPxx raw / EPxx images likewise)")
json.dump(c,open(dst,"w",encoding="utf-8"),indent=1); print("wrote",dst)
# variable frame rate (phone / screen recordings) drifts against the audio once it is cut: say so before any work starts
import subprocess
for s,p in zip(S,a.raw):
    try:
        r=subprocess.run([tqconfig.ffmpeg().replace("ffmpeg","ffprobe"),"-v","error","-select_streams","v:0","-show_entries","stream=r_frame_rate,avg_frame_rate","-of","csv=p=0",p],capture_output=True,text=True,timeout=60).stdout.strip()
        f=[int(x.split("/")[0])/int(x.split("/")[1]) for x in r.replace(chr(10),",").split(",") if "/" in x and not x.strip().endswith("/0")]
        if len(f)>=2 and abs(f[0]-f[1])/max(f)>0.001: print(f"WARNING {s}: variable frame rate ({f[0]:.3f} vs average {f[1]:.3f} fps) - make a constant-frame-rate copy first (ffmpeg -i in -vsync cfr -r {round(f[0])} out) or picture and sound drift apart after cuts")
    except Exception as e: print(f"({s}: frame rate not checked: {e})")
