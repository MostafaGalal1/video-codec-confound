# Is the codec an uncontrolled variable in video-LLM evaluation?

Video-LLM benchmarks distribute **pre-encoded video files**. Nobody reports the CRF,
GOP structure, or resolution of those files, and nobody re-encodes them to a common
standard before comparing models. This repository tests whether that matters.

**Hypothesis.** The encoding of a benchmark's video files measurably changes what a
video LLM scores, and can reorder models against each other. If so, comparisons that
did not control encoding are not decidable from the reported numbers alone.

## Status

This is a **pilot**. Be precise about what has and has not been shown.

### Verified (real measurements, this repo)

- **x264 places keyframes at scene cuts.** On a 3-scene test clip with cuts at frames
  60 and 120, the encoder produced keyframes at exactly `[0, 60, 120]`. Bursty
  whole-frame change is what the encoder's scene detection already keys on.
- **The GOP conditions do what they claim.** `gop_fixed_long` (`-sc_threshold 0`)
  collapsed a 180-frame clip to a **single** keyframe; `gop_short` produced 18.
- **A correct seek-then-decode-forward path is exactly frame-accurate** — 8/8 frames
  identical to a sequential decode under every condition in the grid.
- **The naive seek-and-grab path is not, and its error scales with GOP length.**
  Mean absolute pixel difference vs. a sequential decode: **5.88** with dense
  keyframes, **17.55** at scene-cut keyframes, **81.57** with one keyframe.
- **OpenCV returns the right frames but not the same pixels** (mean abs diff ≈ 0.93),
  because its bundled ffmpeg build differs. Bitwise reproducibility across
  environments is therefore not achievable, though the difference is imperceptible.

### Not yet shown — this is the open question

- **Whether any of this changes model accuracy.** Everything above is about which
  pixels reach the model. Nothing here demonstrates a change in benchmark scores.
- **Whether model rankings reorder.** The machinery to test it is written and tested;
  it has not been run against real models.
- Whether the effect is larger on temporally-sensitive benchmarks than static ones.

The pilot may come back null. A null result is a real outcome and should be reported
as one.

## Layout

| Module | Purpose |
|---|---|
| `vcc/config.py` | The encoding grid. Each condition changes exactly one variable. |
| `vcc/encoding.py` | ffmpeg re-encode and probe, including keyframe positions. |
| `vcc/sampling.py` | Index conventions for "uniformly sample N frames". Pure. |
| `vcc/decoding.py` | Four decode backends and pixel-level divergence. |
| `vcc/metrics.py` | Paired stats: flip rate, exact McNemar, bootstrap CI. |
| `vcc/ranking.py` | Whether encoding reorders models, significance-gated. |
| `vcc/models.py` | Qwen2.5-VL scored by option log-likelihood. |
| `vcc/benchmark.py` | JSONL manifest loading and validation. |
| `vcc/runner.py` | Grid orchestration and summary. |

### Two design decisions that carry the study

**Flip rate is reported separately from accuracy delta.** Aggregate accuracy can be
unchanged while a large share of individual answers flip. `TestFlipRateIsIndependentOfNetDelta`
pins this: 80% of answers change with a net delta of exactly zero.

**Options are scored by log-likelihood, not generated.** Free generation adds sampling
and parsing variance that is indistinguishable from the effect being measured, and the
effects of interest are a few percent.

## Running it

Stage 1 and 2 need no GPU.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -q
```

**Stage 1 — decoder divergence (CPU, minutes).** Run this before spending GPU time.

There are **two independent mechanisms** by which encoding can move a score, and
stage 1 isolates only the first:

1. **Frame selection** — re-encoding changes keyframe placement, so a seeking
   decoder returns different frames. Measured by stage 1, on CPU.
2. **Pixel fidelity** — the same frames carry different pixel values, because
   compression artifacts scale with CRF. Only stage 3 tests this.

A clean stage 1 therefore narrows the hypothesis rather than killing it: it says
frame selection is safe on your decode path, not that encoding is irrelevant.

```bash
python scripts/decoder_divergence.py /path/to/benchmark/videos --limit 20 --csv results/divergence.csv
```

**Stage 2 — build a manifest from MVBench or TVBench.** Both ship per-task JSON
annotations plus a video tree, and both give the answer as a *string*:

```bash
python scripts/build_manifest.py tvbench \
    --annotations ~/data/TVBench/json \
    --videos      ~/data/TVBench/video \
    --output      manifests/tvbench.jsonl \
    --per-task-limit 20          # omit for the full set
```

`mvbench` works identically. The converter prints how many annotations it skipped
**and why** — missing source videos, unresolvable answers, absent task files. That
share defines the evaluated item set and belongs in the paper.

Answer strings are matched to candidates exactly first, then case- and
whitespace-insensitively. An answer matching zero or more than one candidate is
skipped rather than guessed: a duplicated candidate makes the item genuinely
ambiguous, and defaulting to index 0 would corrupt accuracy silently.

Manifest format, if you want to write your own:

```json
{"item_id": "tv_0001", "video": "videos/abc.mp4", "question": "What happens first?", "options": ["He sits", "He stands"], "answer_index": 1}
```

**Stage 3 — accuracy across the grid (GPU).** Run `run_grid` over `PILOT_GRID` with
two or more models; two is the minimum for a ranking claim. On Apple silicon the
model wrapper selects MPS automatically and sets `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## Caveats to keep in the paper

- No condition here is ground truth. Benchmark videos are **already** lossily encoded,
  so `crf18` measures the cost of re-encoding, not a pristine reference.
- A raw ranking inversion is mostly noise at pilot sample sizes. Only
  `RankingComparison.significant_inversions` — where both orderings are individually
  significant — supports the claim that encoding reorders models.
- The `opencv_seek` pixel difference is specific to this environment's bundled ffmpeg
  and may not reproduce elsewhere. Report the versions.
