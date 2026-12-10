# Invariants, tests and what proves the edit is right

Run everything: `python -m pytest tests -q` (needs `pytest`, `hypothesis`). More random episodes: `TQ_FUZZ=200`.

| Tool | What it shows |
|---|---|
| `tests/golden.py` | The deterministic steps (build_edl, detect, make_plan + fades.json, tokens) give byte-identical outputs on frozen copies of real episodes. `freeze <EP>...` once, `record` after an intended change, `check` otherwise. Snapshots live in `.golden/` (gitignored: episode content). |
| `tests/invariants.py` | I1-I21 below, checked on any work dir. |
| `tests/synth.py` + `tests/fuzz.py` | Random two-speaker episodes (turns, pauses, fillers, overlaps, clock shifts, manual cuts, panel edits) through the whole pipeline, every invariant checked. `python tests/fuzz.py <seed> <count>`. |
| `tests/test_props.py` | Laws of the interval algebra (`truth.py`) and the mask helpers (`vadlib.py`), by Hypothesis and by exhaustion on a bounded domain; the frame/time round trip of the Premiere tools for every frame of a 6-hour timeline at 8 frame rates. |
| `tests/mutants.py` | Plants deliberate bugs (including reverted past fixes) and confirms the suite fails. |

## The invariants
- I1 kept segments are whole frames, sorted, disjoint. I2 they stay inside the show range. I3 video pieces cover exactly the kept segments; layouts are a speaker or "both". I4 every audio clip lies inside one kept segment.
- I5 timeline show length = kept frames. I6 clips have positive length, non-negative source in, stay on the timeline. I7 no two clips overlap on a track. I8 every speaker video track tiles the programme.
- I9 sync: every clip shows the same reference frame as the picture under it. I10 exactly one layout is on at any time and the solo backgrounds follow it. I11 `switches` are exactly the layout changes and every layout track has an edit there.
- I12 markers on frames inside the timeline, nests and outro window sane. I13 both fades fit their clip. I14 per-cut fades sit on a dialogue edit. I15 no audio edge inside a kept word (hand edges exempt: review-pinned edges, show start/end; tokens without letters such as the transcript's "-" cut-off mark are not words).
- From past bugs: I16 a hand-drawn or hand-edited cut is removed exactly. I17 a drawn mute silences that speaker. I18 no 1-frame holes or 1-frame segments. I19 detector candidates lie inside kept picture. I20 a "nonspeech" candidate never covers a transcribed word.

## Status
Proved on a bounded domain (exhaustive): interval laws, mask laws, frame/time round trip.
- I21 loose intro/outro: every recipe clip is in the plan at anchor + offset + at with its source range, never before frame 0, never together with a nest for the same part, and a rerun removes it first.

Hold on every real snapshot and every random episode tried: I1, I3-I14, I16-I21.
Known counterexamples (reported by the tests, not asserted, because fixing them changes real edits):
- **I2**: the first/last kept segment can extend a few frames past `show.start` / `show.end` (edge padding is applied after the range is clipped).
- **I15**: some audio edges land more than one frame inside a word that is otherwise kept. With loosely timed transcripts most are timing errors of the transcript; with aligned transcripts each one is worth a listen.
- **Edits on loud audio** (`invariants.loud_edges`): build_edl moves any non-hand edit that sits on loud audio to the nearest quiet frame (outward <= `cut.edge_repair_out` = 6 frames, inward <= `cut.edge_repair_in` = 3; loud = `cut.edge_loud_db` = 6 dB over the mic threshold). Edits with no quiet frame in reach stay and are counted in `edl.json` stats (`edges_left_loud`). Property: the repair never adds a loud edit.
Found by the fuzzer and fixed: build_edl crashed when a recording ended before `show.end`.
