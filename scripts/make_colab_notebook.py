#!/usr/bin/env python3
"""Generate notebooks/colab_pilot.ipynb.

The notebook is generated rather than hand-written so the cell sources stay
readable and reviewable in this file, and so regenerating after a change to the
harness is one command.
"""

from __future__ import annotations

import json
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent.parent / "notebooks" / "colab_pilot.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip().splitlines(True),
    }


CELLS = [
    md("""
# Codec confound pilot — Colab runner

Tests whether the **encoding** of a benchmark's video files changes what a video LLM
scores, and whether it can reorder models against each other.

Two independent mechanisms are in play. Keep them separate when reading results:

1. **Frame selection** — re-encoding moves keyframes, so a seeking decoder returns
   different frames. Stage 1 measures this, on CPU.
2. **Pixel fidelity** — the *same* frames carry different pixel values as CRF rises.
   Only Stage 3 measures this.

A clean Stage 1 narrows the hypothesis; it does not kill it.

**Run order:** setup → download → manifest → Stage 1 (CPU) → Stage 3 (GPU) → analysis.

Stage 3 checkpoints every scored answer to Drive, so a disconnect costs at most one item.
"""),
    md("## 1. Environment"),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no GPU (fine for Stage 1)"
print()
!df -h /content | tail -1
!ffmpeg -version 2>/dev/null | head -1 || echo "ffmpeg missing"
"""),
    code("""
# ffmpeg is normally preinstalled on Colab; av/opencv usually are not.
!apt-get -qq install -y ffmpeg > /dev/null 2>&1
!pip -q install av opencv-python-headless scipy numpy
!pip -q install "transformers>=4.49" accelerate qwen-vl-utils
print("deps installed")
"""),
    md("""
### Get the harness onto Colab

Clones from GitHub by default. Clear `REPO_URL` to upload a zip instead.

Re-run this cell after pushing changes — it pulls if the clone already exists, so the
notebook picks up harness updates without a fresh runtime.
"""),
    code("""
import os, sys, zipfile, shutil
from pathlib import Path

REPO_URL = "https://github.com/MostafaGalal1/video-codec-confound.git"
PROJECT = Path("/content/video-codec-confound")

if REPO_URL and PROJECT.exists():
    !cd {PROJECT} && git pull -q && echo "pulled latest"

if REPO_URL:
    if not PROJECT.exists():
        !git clone -q $REPO_URL $PROJECT
elif not PROJECT.exists():
    from google.colab import files
    print("Upload a zip of the project directory:")
    uploaded = files.upload()
    name = next(iter(uploaded))
    with zipfile.ZipFile(name) as archive:
        archive.extractall("/content")
    # Handle a zip that contains the folder at its root or one level down.
    if not PROJECT.exists():
        candidates = [p for p in Path("/content").glob("*/vcc") if p.is_dir()]
        if not candidates:
            raise SystemExit("could not find a 'vcc' package in the uploaded zip")
        shutil.move(str(candidates[0].parent), str(PROJECT))

sys.path.insert(0, str(PROJECT))
import vcc
print("harness version", vcc.__version__, "at", PROJECT)
"""),
    code("""
# Sanity-check the harness before trusting any number it produces.
!cd {PROJECT} && python -m pytest tests/ -q 2>&1 | tail -3
"""),
    md("""
## 2. Download the benchmark

TVBench is ~26.6GB in full. Start with a couple of tasks — enough for a go/no-go
signal, and it keeps you inside Colab's disk budget.

Run the discovery cell first: repository layouts change, and downloading blind
wastes the session.
"""),
    code("""
from huggingface_hub import list_repo_files

DATASET   = "tvbench"                     # or "mvbench"
REPO_ID   = {"tvbench": "FunAILab/TVBench", "mvbench": "OpenGVLab/MVBench"}[DATASET]

files_in_repo = list_repo_files(REPO_ID, repo_type="dataset")
print(f"{len(files_in_repo)} files in {REPO_ID}\\n")
print("top-level entries:")
for entry in sorted({f.split("/")[0] for f in files_in_repo}):
    print("  ", entry)
print("\\nfirst 25 paths:")
for f in files_in_repo[:25]:
    print("  ", f)
"""),
    code("""
from huggingface_hub import snapshot_download

# Adjust these after reading the listing above. Two tasks is plenty for a pilot.
TASKS = ["action_count", "scene_transition"]

patterns = ["*.json", "json/*"]
for task in TASKS:
    patterns += [f"video/{task}/*", f"{task}/*", f"*{task}*.zip", f"*{task}*.tar*"]

local = snapshot_download(
    REPO_ID,
    repo_type="dataset",
    allow_patterns=patterns,
    local_dir="/content/data/benchmark",
)
print("downloaded to", local)
!du -sh /content/data/benchmark
"""),
    code("""
# Extract any archives the download produced, then show the resulting tree.
import subprocess, tarfile, zipfile
from pathlib import Path

root = Path("/content/data/benchmark")
for archive in list(root.rglob("*.zip")):
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(archive.parent)
    archive.unlink()
for archive in list(root.rglob("*.tar*")):
    with tarfile.open(archive) as handle:
        handle.extractall(archive.parent)
    archive.unlink()

videos = [p for p in root.rglob("*") if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".avi", ".mov")]
jsons  = list(root.rglob("*.json"))
print(f"{len(videos)} video files, {len(jsons)} json files")
print("\\nsample video paths:")
for p in videos[:5]:
    print("  ", p.relative_to(root))
print("\\njson files:")
for p in jsons[:10]:
    print("  ", p.relative_to(root))
"""),
    md("""
## 3. Build the manifest

The converter resolves each annotation's video on disk and turns the answer *string*
into an index. It refuses to guess when an answer matches zero or several candidates,
and reports every skip with a reason — that share defines your evaluated item set and
belongs in the paper.

Set `ANNOTATIONS` and `VIDEOS` from the tree printed above.
"""),
    code("""
ANNOTATIONS = "/content/data/benchmark/json"    # directory of <task>.json
VIDEOS      = "/content/data/benchmark/video"   # root of the video tree
MANIFEST    = "/content/manifests/pilot.jsonl"

!cd {PROJECT} && python scripts/build_manifest.py {DATASET} \\
    --annotations {ANNOTATIONS} \\
    --videos      {VIDEOS} \\
    --output      {MANIFEST} \\
    --tasks {" ".join(TASKS)} \\
    --per-task-limit 50
"""),
    md("""
## 4. Stage 1 — decoder divergence (CPU, no GPU needed)

Does re-encoding change *which frames* reach the model? Run this before spending GPU
time. A column reading `1.00` means that decode path is frame-accurate and safe.
"""),
    code("""
!cd {PROJECT} && python scripts/decoder_divergence.py {VIDEOS} \\
    --limit 15 --num-frames 32 \\
    --work-dir /content/work/divergence \\
    --csv /content/results/divergence.csv

# Reclaim the disk the divergence sweep used.
!rm -rf /content/work/divergence && df -h /content | tail -1
"""),
    md("""
## 5. Stage 3 — accuracy across the encoding grid (GPU)

Checkpoints go to Drive so a disconnect costs at most one item. The videos stay on
local disk — do not write 26GB of re-encodes to Drive.
"""),
    code("""
from google.colab import drive
drive.mount('/content/drive')

CHECKPOINT = "/content/drive/MyDrive/vcc/outcomes.jsonl"
Path(CHECKPOINT).parent.mkdir(parents=True, exist_ok=True)
print("checkpointing to", CHECKPOINT)
"""),
    code("""
import shutil
from pathlib import Path
from vcc.benchmark import load_manifest
from vcc.config import PILOT_GRID
from vcc.runner import RunConfig, estimate_peak_disk_bytes

items  = load_manifest(Path(MANIFEST))
config = RunConfig(work_dir=Path("/content/work"), num_frames=32, backend="pyav_seek")

# Re-encodes are retained, not streamed away, so the second model reads the same
# files the first one did. Check this fits before starting.
retained_gb = estimate_peak_disk_bytes(items, PILOT_GRID, cleanup=False) / 1e9
free_gb = shutil.disk_usage("/content").free / 1e9
print(f"{len(items)} items, {len(PILOT_GRID)} conditions")
print(f"re-encodes retained: ~{retained_gb:.2f} GB against {free_gb:.1f} GB free")
assert retained_gb < free_gb * 0.5, "not enough disk to retain re-encodes; see the note below"
"""),
    md("""
### One model at a time

Two models are the minimum for a ranking claim, but holding both on a T4 is tight,
so they run in sequence and the checkpoint store combines them at analysis time.

Sequential runs are **not** automatically equivalent to a joint one. Models scored in
the same `run_streaming` call share a single decode, so they provably see identical
pixels. Models scored in separate calls only do so if the re-encoded files still
exist when the second model starts — otherwise they are regenerated, and every
cross-model claim quietly depends on ffmpeg being bit-reproducible.

So `cleanup=False` here. `encode` returns an existing file untouched, which makes
the shared input a property of the code path rather than an assumption about the
encoder. The cost is disk, which the cell above checks; the gain is that the ranking
comparison is actually paired. The cell after the run verifies nothing was
regenerated in between.
"""),
    code("""
import gc, torch
from vcc.models import QwenVideoQA
from vcc.runner import run_streaming
from vcc.store import OutcomeStore
from vcc.verify import fingerprint_encodings

MODEL_IDS = ["Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen2-VL-2B-Instruct"]
FINGERPRINTS = {}

for model_id in MODEL_IDS:
    print(f"\\n=== {model_id} ===")
    model = QwenVideoQA(model_id)
    try:
        with OutcomeStore(Path(CHECKPOINT)) as store:
            run_streaming(
                {model_id: model}, items, PILOT_GRID, config, store,
                cleanup=False, on_error="skip", progress_every=5,
            )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    FINGERPRINTS[model_id] = fingerprint_encodings(Path("/content/work") / "encoded")
    print(f"encoded set: {len(FINGERPRINTS[model_id])} files")
"""),
    md("""
Now check the claim rather than trusting it. Every model after the first must have
read byte-identical inputs; if the runtime restarted mid-run the files were rebuilt,
and this is where that shows up.
"""),
    code("""
from vcc.verify import compare_fingerprints

report = compare_fingerprints(FINGERPRINTS)
print(report.describe())
if not report.identical:
    print("\\nCross-model ranking claims are NOT valid for the differing files above.")
"""),
    md("""
## 6. Analysis

Paired statistics against the `source` condition. Analysis trims to items scored under
**every** condition and model — paired tests need an identical item set everywhere.

Read three things, in this order:

- **flip_rate** — share of answers that changed. Can be large while accuracy is flat.
- **p_holm** — whether the accuracy change survives correction. Every (condition, model)
  test belongs to one family; eight of them judged at 0.05 would throw a false positive
  about a third of the time, so the raw p is shown but the *adjusted* one decides.
- **significant inversions** — the only evidence that encoding *reorders* models. A raw
  inversion at pilot sample sizes is mostly noise.
"""),
    code("""
from vcc.runner import summarise, save_summary
from vcc.store import OutcomeStore, complete_items, trim_to_common_items

grid       = OutcomeStore(Path(CHECKPOINT)).to_grid()
conditions = tuple(c.name for c in PILOT_GRID)
models     = tuple(MODEL_IDS)

common = complete_items(grid, conditions, models)
print(f"{len(common)} items complete across all {len(conditions)} conditions x {len(models)} models")
if not common:
    raise SystemExit("no fully-scored items yet — let the run finish")

summary = summarise(trim_to_common_items(grid, common))
save_summary(summary, Path("/content/drive/MyDrive/vcc/summary.json"))

print(f"n={len(common)} items, {summary['n_tests_in_family']} tests, "
      f"{summary['correction']} corrected")
print(f"\\n{'condition':<16}{'model':<26}{'acc':>14}{'delta':>9}{'flip':>8}"
      f"{'p_raw':>9}{'p_holm':>9}{'sig':>5}")
print("-" * 96)
for condition, block in summary["conditions"].items():
    for model, stats in block["per_model"].items():
        acc = f"{stats['ref_accuracy']:.3f}->{stats['var_accuracy']:.3f}"
        print(f"{condition:<16}{model.split('/')[-1]:<26}{acc:>14}"
              f"{stats['delta']:>+9.3f}{stats['flip_rate']:>8.3f}"
              f"{stats['mcnemar_p']:>9.4f}{stats['mcnemar_p_holm']:>9.4f}"
              f"{('yes' if stats['significant'] else 'no'):>5}")
"""),
    code("""
print("Ranking stability (does encoding reorder the models?)\\n")
for condition, block in summary["conditions"].items():
    ranking = block["ranking"]
    if ranking is None:
        print(f"{condition}: needs >=2 models")
        continue
    raw = ranking["inversions"]
    sig = [i for i in raw if i["reference_p"] < 0.05 and i["variant_p"] < 0.05]
    print(f"{condition:<16} tau={ranking['kendall_tau']:+.2f}  "
          f"raw inversions={len(raw)}  significant={len(sig)}")
    for inversion in sig:
        print(f"    {inversion['model_a']} vs {inversion['model_b']}: "
              f"{inversion['reference_delta']:+.3f} -> {inversion['variant_delta']:+.3f}")
"""),
    md("""
## Reading the outcome honestly

**If flip rates are low and no significant inversions appear**, that is a null result at
this sample size. Report it as one, and report the item count — a pilot of 100 items
cannot detect a 2% effect. Scale up before concluding anything stronger.

**If flip rates are high but accuracy deltas are near zero**, that is the more interesting
outcome: the benchmark's aggregate score is stable while individual answers are not, which
means per-item agreement is not reproducible across encodings even though leaderboards look
settled.

**If significant inversions appear**, that is the headline — but confirm it survives more
items and a third model before writing it up.

Whatever the result: the encoding of the source files, the ffmpeg version, the decode
backend, and the frame-index convention all belong in the paper. Their absence from prior
work is the point being made.
"""),
]

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}


def main() -> int:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(NOTEBOOK, indent=1), encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
