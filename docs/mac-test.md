# Testing on a Mac (Apple Silicon)

Nothing here has run on a Mac yet. This walks through it once; note what fails and send it back.
Claude Code can do all of it: open Terminal, run `claude` in an empty folder and say "follow
https://github.com/stxss/podcast-edit-pipeline/blob/main/docs/mac-test.md".

1. Install the basics (Terminal):
   ```
   brew install python ffmpeg node gh
   gh auth login                      # only needed for a private show profile repo
   ```
2. Clone the repos side by side:
   ```
   git clone https://github.com/stxss/podcast-edit-pipeline.git
   git clone https://github.com/stxss/premiere-mcp.git
   gh repo clone <you>/<your-show-profile>       # or copy examples/show and fill it in
   cd podcast-edit-pipeline
   python3 -m pip install -r requirements-mac.txt -r requirements-dev.txt
   cp local.example.json local.json
   ```
   Edit `local.json`: `show_dir` (the show profile folder), `media_root` (where the episode folders go),
   `premiere_mcp` (the premiere-mcp clone). Leave `gpu_python` and `whisper_python` empty (one Python does everything).
   Optional: a `CLAUDE.local.md` in this folder with the line `@../<your-show-profile>/SHOW.md` so Claude loads the
   show's rules (the path is relative to this folder).
3. Run the checker and the tests, fix what they say:
   ```
   python3 tq/doctor.py
   python3 -m pytest tests -q
   ```
4. Copy one episode's work folder from the editing PC into `media_root` (cloud drive or USB; audio never goes to
   GitHub). The 16 kHz `<id>.wav` per speaker is enough for the speed test; add `<id>_48k.wav` for the review panel.
5. Transcription speed and quality (the main unknown on a Mac):
   ```
   time python3 tq/asr_whisper.py EP01
   ```
   Write down the time per file. Then `python3 tq/run_post.py EP01 --no-render-check` (alignment + cut list on CPU;
   write down that time too), and `python3 tq/run_post.py EP01` once with the render check.
6. Review panel: `python3 tq/review.py EP01`, open http://127.0.0.1:8790, play a few joins.
7. Premiere: premiere-mcp README (UXP plugin, CEP helper with the macOS commands), `cd ../premiere-mcp/server && npm
   install`, `export PREMIERE_MCP_DIR=...` in `~/.zshrc`, start `claude` in this folder, `/mcp` should show
   premiere-pro connected.

Optional, if the Mac has 32 GB+ memory: build NeMo-Speech.cpp with its `metal-asr` preset, download the Nemotron 3.5
Transcribe IQ4_NL + encoder GGUF files, set `nemo_speech`, `nemotron_model` and `asr_device` in local.json and compare
`tq/asr_nemotron.py` against `tq/asr_whisper.py` on the same episode (`tq/asr_score.py` prints the comparison).
