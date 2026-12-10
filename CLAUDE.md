# Podcast edit pipeline (engine)

Turns one raw recording per speaker (each speaker records locally, clap at the start) into a finished Premiere Pro
sequence: cuts, split/solo layout, transitions, markers, intro/outro. This repo is the engine only. Everything about a
particular show lives in its **show profile**, a folder outside the repo:
- `show.json`: speakers, Premiere track layout, template items/nests, transforms, pacing and detector tuning
  (format: `examples/show/show.json`, field list in `docs/show-profile.md`)
- `episodes/<EP>.json`: one config per episode (cuts, chapters, sync, ...)
- `DECISIONS.md`: **read first, every session, before any other work**: every decision and correction the editor has
  made, in one list (its "Learned automatically" section is rewritten by `python tq/learn.py --write`). When the editor
  corrects something, add the rule there in the same turn; never leave a correction only in the conversation
- `SHOW.md`: the show's own rules (style, cut habits, what the editor wants) - read it before any episode work
- `EDITORIAL.md`: editorial targets for the `editorial` agent (cold open length, chapter count, shorts)
- `WISHLIST.md`: the editor's running wishes for the tool and the show (optional); read at the start of every episode, done lines move to Done
- `learnings.md`: measurements and history for that show; optional `premiere/` fallback step scripts

Setup check: `python tq/doctor.py [EP]`. Per-machine paths live in the gitignored `local.json` (template `local.example.json`): `show_dir` (the default show
profile), `media_root` (raw media; per show under "shows"), premiere-mcp clone, GPU Python, ffmpeg.
`python tq/tqconfig.py <EP>` prints what resolves. A gitignored `CLAUDE.local.md` can import the show's rules
(`@<show_dir>/SHOW.md`) so they load automatically on that machine.
Never put show content (names, episode text, cut lists) or absolute machine paths into this repo.

## Working rules
- Time every automated editing job with the system clock (`Date.now()` inside `ppro_execute_script`) and report it.
- Never delete files (renders, assets, bin items) without asking. Removing clips/markers inside a sequence is fine.
- If an edit would overwrite the editor's manual work on a sequence, ask first or work on a duplicate.
- Look again before handing over. After every pass (cuts, transcription, alignment, detector, placement, graphics),
  check your own output against the sound or the frames: re-transcribe the rendered edit (`check_render`, seconds on
  the GPU) and listen to / look at every spot you were unsure of, every join that changed a word, every transition frame.
  Fix what is wrong and look again; repeat until a fresh look finds nothing. Report what the second look changed.

## Tools
- MCP `premiere-pro` (see `.mcp.json`; needs the env var `PREMIERE_MCP_DIR` = the premiere-mcp clone). Premiere must have Window > UXP Plugins > MCP Bridge open.
- Transcription: `python tq/asr_whisper.py <EP>` runs anywhere (Whisper large-v3-turbo + filler prompt; mlx-whisper on Apple Silicon, faster-whisper elsewhere; README has the measured comparison). On an NVIDIA GPU it runs faster-whisper's batched mode: about 12 s for a 45-minute two-mic episode, as many real fillers as Nemotron and far fewer invented words (README table; scored with `tq/asr_score.py` and against the sound). Alternative: NVIDIA Nemotron 3.5 Transcribe, verbatim mode (`python tq/asr_nemotron.py <EP>`; NeMo-Speech.cpp in `tools/nemo-speech`, GGUF in the HF cache, `asr_device` in local.json), ~25 min for the same episode. Word times always come from `tq/align.py` (sound), Nemotron's own times for words the aligner can't hear (numbers).
- `tq/align.py` / `tq/verify_cuts.py` need torch + torchaudio: run them with `gpu_python` from local.json.
- Scripts in `tq/` take an episode: a config path or a bare name (`EP01`) looked up in `show_dir/episodes/`. Speakers are the show's list; the first speaker's audio is the time base ("reference audio"); per-speaker files in the work dir are named by speaker id (`<id>.wav`, `<id>_tr_*.json`).
- Premiere placement = six premiere-mcp batch tools that take `plan_file` (absolute path of `<work>/plan.json`) (list in `premiere/_README.md`, read it first: UXP gotchas). They execute `plan.json` from `tq/make_plan.py`; all show-specific names come from `plan.json["spec"]`. Change make_plan.py keys together with premiere-mcp `server/src/plan-tools.js`.

## Pipeline (run as `/edit-episode <EP>`)
1. `python tq/new_episode.py <EP> <raw per speaker, in show order>` (with `premiere.project_template` in show.json it also copies the template project to `<EP>/<EP>.prproj`: open that project in Premiere, rename its `EPxx` / `EPxx Shorts` sequences and `EPxx raw` / `EPxx images` bins to the episode); import the raw files into `<EP> raw`; create a video-only and an audio-only subclip per speaker named as in the episode config `premiere.items` (`createSubClipAction(name,in,out,false,{takeVideo,takeAudio})`). Intro/outro come from the nests named in show.json.
2. Sync from the clap: audio onset (5 ms RMS jump) and the video frame where the hands meet (check a frame sheet: the frame-diff peak is the swing, contact is 1-2 frames later; seek once and count frames, -ss per clip isn't frame-exact on HEVC). Write `sync.shift_s` (seconds to add to each speaker's clock to reach the reference clock) and `sync.offsets_frames` (`<id>V`, `<id>A`: source frame offsets vs reference audio) to the config.
3. Extract 16 kHz mono `<id>.wav` per speaker, then `python tq/asr_whisper.py <EP>` (default; writes `<id>_tr_whisper.json`) or, only if the show asks for it, `python tq/asr_nemotron.py <EP>` (`<id>_tr_nemotron.json`; set `transcripts_unaligned` to them). Also run `ppro_premiere_transcribe` on each speaker's AUDIO subclip -> `<work>/<id>_tr_premiere.json` (Premiere tags fillers Whisper misses as "disfluency"; detect.py merges them as filler tokens). Set `mic_threshold_db` per speaker from a bleed check (mic level while only the other speakers talk vs own words).
4. `python tq/tokens.py <EP>` (indexed tokens: words, fillers, repeats, silence, noise), then the editorial pass (subagent `editorial`) on `tokens.txt`; it answers manual cuts as token ranges, `tq/tokens.py <EP> --cuts` turns them into seconds. Write show start/end, manual cuts, cold open, chapters and shorts into the config.
5. `python tq/run_post.py <EP>`: align, sound_events (once per episode: what every wordless sound is, AST AudioSet + mouth clicks + clipping; laughs are never muted or cut, `tq/sound_eval.py` scores it against the editor), build_edl, detect, verify_cuts, make_plan (also writes fades.json), tokens and check_render (the whole edit rendered and re-transcribed, differences tied to joins), independent steps in parallel, every step timed.. verify_cuts and check_render cache their results in `<work>/check/`, so a rebuild after a review re-checks only what changed.
6. Review panel: `python tq/review.py <EP>` (run in the background) -> http://127.0.0.1:88NN, NN = episode number (EP08 -> 8808; fixed, so it can be bookmarked). Put that link on the last line of every reply while the editor is reviewing. Listen tab: plays the edit as it stands and stops only at the unsure spots (Y cut / N keep, replayed at once; spots other cuts already removed are skipped; drag the spot's edges on its waveform). Extra panels from local.json "panels" are tabs of their own. To open it from the other machine too, set local.json "panel_listen": ["tailscale"]: it also listens on this machine's Tailscale address (http://<machine>:88NN, tailnet only, never 0.0.0.0) and the panels accept that host. Two browsers at once are safe: every save carries the revision the page loaded, a page that is behind is refused (red bar: reload) instead of overwriting the newer review. The editor keeps/undoes EDL cuts, ticks detector cuts/mutes (high pre-ticked), draws extra cut/mute sections (+ cut / + mute or C / M, Del deletes), edits cold open/chapters/shorts; every change autosaves -> review.json (atomic, previous kept as review.prev.json; decisions for items no longer listed are carried over) + config. Then rerun build_edl (applies review.json; `--no-review` ignores it). After every review: `python tq/learn_review.py --write` (counts what the editor reversed per kind across all reviewed episodes; a rule that holds on every held-out episode goes into show.json `review`: `quiet` = the Listen tab stops asking, `flip` = the other default; also SHOW.md and learnings.md).
7. Premiere (save first, close other long timeline tabs), one call per step with `{sequence, plan_file}`: `ppro_place_from_plan` (must return ok:true), `ppro_set_layout`, `ppro_add_video_transitions`, `ppro_set_markers_from_json`, `ppro_place_intro_outro` (loose clips from the show's intro/outro recipe, or nests); then `ppro_audio_transitions {sequence, plan_file, all_edits: true, transition: <show.json premiere.dialogue_fade, default Constant Power>}` (2f transitions on the dialogue tracks; never volume keyframes), then `ppro_audio_transitions {sequence, plan_file}` for the per-cut fades in `plan.json` `audio_fades`. Then save.
8. Verify: export frames (split, solo, dissolve, outro), check colors/transitions from the saved .prproj, check no gate/cut edge lands inside a word (`python tests/invariants.py <work> <episode.json> <show.json>`). After the final export measure loudness (`ffmpeg -i <export> -af ebur128=peak=true -f null -`): target about -14 LUFS integrated, true peak at most -1 dBTP; report both.
9. After the editor's own pass: `python tq/restore_markers.py <EP> <timeline dump>` (markers his cuts deleted; add them back), `python tq/compare_editor.py <EP>` against their timeline (timeline dump + `editor_truth` in the config), then `python tq/learn.py --write` (every episode: what he still cut after us, by kind, and the trend) -> fold the differences into the show's DECISIONS.md / SHOW.md / show.json. Every correction the editor makes becomes a written Do / Don't rule there (with the example that caused it), so the next episode starts from it.

## Cut rules (engine defaults; a show can tune them in show.json "cut"/"detect" and SHOW.md)
- Pacing: leave pauses < 0.6 s alone; when cutting a pause keep ~0.20 s after the last word, ~0.14 s before the next. After a removed filler the buffer before the next word is tighter (`cut.filler_head`, 2 frames). No micro-trims.
- Never cut inside a kept word; snap edges to the quietest frame nearby. A filler cut with no quiet valley is worse than the filler: skip it.
- Cut: um/uh, stutters, false starts ("And-", "I-", "So", "you know", "I mean" before the real start), restarts (keep the clean take), coughs, breaths that stick out, clicks/lip smacks, background noise.
- "like": cut only when repeated, stuttered or a pure filler; keep it when it belongs to the sentence. Keep most natural "I, I" repeats; don't over-cut.
- Off-screen speaker: their backchannels ("yeah", "right") go unless the dialogue needs them.
- A mic that hears the other speakers (no headphones): gate each mic to its own speaker's speech (build_edl does this).
- Be careful with manual restart cuts: prefer cutting less.

## Layout (from show.json "premiere")
- Split by default; solo when one speaker holds the floor >= `cut.solo_min_s` of kept time. `layout_transition` at every layout switch on all layout tracks.
- Tracks, backgrounds, divider, split transforms, labels, intro/outro nests and the outro overlay window are all show settings; `docs/show-profile.md` lists them.
