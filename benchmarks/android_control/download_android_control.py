#!/usr/bin/env python3
"""Download the AndroidControl benchmark.

============================  STATUS  ============================
Downloader for the AndroidControl benchmark.
This script is a *documented, runnable* downloader.  The exact on-disk schema
(field names, accessibility-tree serialization, action JSON keys) is verified
against the cited sources below, but the *parsing* details in
``data/adapters/android_control.py`` carry explicit ``# ASSUMPTION:`` markers
that MUST be confirmed by inspecting a few real records (see the
``--inspect`` mode at the bottom of this file).
=================================================================

WHAT IS ANDROIDCONTROL
----------------------
AndroidControl (Li et al., "On the Effects of Data Scale on UI Control Agents",
NeurIPS 2024) is a dataset of 15,283 human demonstrations of everyday tasks on
833 Android apps across 40 categories.  Each episode carries:
  * a high-level goal (HL) for the whole episode,
  * per-step low-level instructions (LL),
  * a screenshot + accessibility tree per state,
  * one action per transition, encoded as a JSON dict keyed by ``action_type``.

Splits (Table 3 of arXiv:2406.03679):
  train       13,604 episodes / 74,722 step-actions / 769 apps
  validation     137 episodes /    690 step-actions /  99 apps
  test (IDD)     721 episodes /  3,897 step-actions / 296 apps
(There are also OOD test variants -- app/category/task unseen -- used to measure
generalization.)

Action space (Table 6 of arXiv:2406.03679), verbatim ``action_type`` values and
their parameter keys:
  click        {"action_type":"click","x":<int>,"y":<int>}
  long_press   {"action_type":"long_press","x":<int>,"y":<int>}
  type         {"action_type":"type","text":<str>,"x":<int>,"y":<int>}
  scroll       {"action_type":"scroll","direction":"up|down|left|right"}
  navigate_home{"action_type":"navigate_home"}
  navigate_back{"action_type":"navigate_back"}
  open_app     {"action_type":"open_app","app_name":<str>}
  wait         {"action_type":"wait"}
  status/term. {"action_type":"status","goal_status":"successful|infeasible"}
NOTE: the GCS README lists "input_text" as the raw key; the paper writes "type".
A "type" in the paper is a click-at-(x,y) followed by text entry, so it carries
BOTH coordinates and text.  This is a real ambiguity -- ASSUMPTION resolved in
the adapter, but verify it.

LICENSE
-------
Apache License 2.0 (Copyright 2024 The Google Research Authors).  The parsed HF
mirror is also Apache-2.0.  Verify before redistribution.

SOURCES (all retrieved 2026-05):
  * Official data + README (GCS bucket + TFRecord schema + action_type list):
    https://github.com/google-research/google-research/tree/master/android_control
    https://github.com/google-research/google-research/blob/master/android_control/README.md
    GCS bucket: gs://gresearch/android_control/
  * Paper (splits, action table, metric):
    https://arxiv.org/abs/2406.03679  (HTML: https://arxiv.org/html/2406.03679v5)
  * Parsed HF mirror (a11y tree already decoded to python dicts/pkl):
    https://huggingface.co/datasets/HarrytheOrange/parsed_AndroidControl
  * Alternative HF mirror (smolagents):
    https://huggingface.co/datasets/smolagents/android-control
  * Curated benchmark / metric discussion (bbox-vs-distance tolerance):
    https://arxiv.org/abs/2510.18488  (AndroidControl-Curated)

THREE DOWNLOAD ROUTES (pick one):
  (A) gsutil  -- the original GZIP-compressed TFRecords from Google's GCS bucket.
                 Most faithful, but you MUST parse TFRecords + decode the
                 accessibility-tree protobufs yourself.
  (B) huggingface  -- the parsed mirror; a11y trees already decoded.  Easiest to
                 wire into the adapter; recommended for the first check.
  (C) git/hub  -- not applicable for the data itself (the google-research repo
                 hosts only README + helper code, not the TFRecords).

Run:
  python benchmarks/android_control/download_android_control.py --route hf     --out data/AndroidControl
  python benchmarks/android_control/download_android_control.py --route gcs    --out data/AndroidControl
  python benchmarks/android_control/download_android_control.py --route splits --out data/AndroidControl
  python benchmarks/android_control/download_android_control.py --inspect data/AndroidControl

The parsed HF mirror ships ``all_forest_dict.zip`` (one pkl per screenshot):
that zip is the a11y-tree source — the adapter opens it lazily and reads
per-episode/per-step forests on demand, so keep it next to the jsonl.
``--route splits`` fetches the official ``splits.json`` episode-id lists
(train/validation/test) over plain HTTPS; the adapter uses it to hold out the
official validation episodes.  ``--route hf`` fetches it automatically too.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Hosts / identifiers (verified against the cited sources).
# ---------------------------------------------------------------------------
GCS_BUCKET = "gs://gresearch/android_control/"
# Public-read object; no gsutil/auth needed for the split lists.
SPLITS_URL = "https://storage.googleapis.com/gresearch/android_control/splits.json"
HF_PARSED_REPO = "HarrytheOrange/parsed_AndroidControl"
HF_SMOLAGENTS_REPO = "smolagents/android-control"

# TFRecord parsing dependency note (route A): the raw files are
#   *.tfrecord  with compression_type="GZIP"
# Decoding requires `tensorflow` (tf.data.TFRecordDataset) AND the
# accessibility-tree protobuf schema `android_accessibility_forest_pb2`
# vendored from the google-research/android_control repo (it is NOT on PyPI).
# See README issue #2120 "Decoding and using AndroidControl Accessibility Trees".
_TFRECORD_DEPS_NOTE = (
    "Route 'gcs' yields GZIP TFRecords. To parse them you need:\n"
    "  pip install tensorflow\n"
    "  # plus the protobuf defs from the google-research repo:\n"
    "  #   android_control/proto/android_accessibility_forest_pb2.py\n"
    "  #   (generate via protoc, or copy from the repo); these are NOT on PyPI.\n"
    "Each record field map (paper + README):\n"
    "  episode_id:int, goal:str(HL), screenshots:list[bytes(PNG)],\n"
    "  accessibility_trees:list[bytes(serialized AndroidAccessibilityForest)],\n"
    "  screenshot_widths:list[int], screenshot_heights:list[int],\n"
    "  actions:list[str(json)] (len == #screenshots-1),\n"
    "  step_instructions:list[str(LL)] (len == #actions).\n"
    "Prefer route 'hf' for the first check -- a11y trees come pre-decoded."
)


def _run(cmd: list[str]) -> int:
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def download_gcs(out_dir: Path) -> None:
    """Route A: pull the original GZIP TFRecords from Google's public GCS bucket."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(_TFRECORD_DEPS_NOTE, flush=True)
    # gsutil ships with the Google Cloud SDK. `-m` parallelizes; bucket is public
    # so no auth/billing project is required for read.
    rc = _run(["gsutil", "-m", "cp", "-r", GCS_BUCKET + "*", str(out_dir)])
    if rc != 0:
        print(
            "gsutil failed. Install the Cloud SDK (https://cloud.google.com/sdk) "
            "or use `--route hf`. The bucket is public-read: "
            f"{GCS_BUCKET}",
            file=sys.stderr,
        )
        sys.exit(rc)
    print(f"Downloaded raw TFRecords to {out_dir}", flush=True)


def download_splits(out_dir: Path) -> None:
    """Fetch the official splits.json (train/validation/test episode-id lists)."""
    import urllib.request

    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "splits.json"
    try:
        with urllib.request.urlopen(SPLITS_URL, timeout=60) as resp:
            payload = resp.read()
        splits = json.loads(payload)
        dest.write_bytes(payload)
        counts = {k: len(v) for k, v in splits.items()}
        print(f"Downloaded splits.json to {dest} ({counts})", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(
            f"splits.json fetch failed ({exc!r}). The adapter then falls back to "
            "a deterministic md5(episode_id) hash hold-out (see configs/"
            "android_control_grpo_fullft.yaml).",
            file=sys.stderr,
        )


def download_hf(out_dir: Path, repo: str = HF_PARSED_REPO) -> None:
    """Route B: pull the parsed mirror via huggingface_hub (a11y trees decoded)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "huggingface_hub not installed. Run: pip install huggingface_hub\n"
            "Then re-run with --route hf.",
            file=sys.stderr,
        )
        sys.exit(1)

    local = snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        local_dir=str(out_dir),
        # ASSUMPTION: the parsed repo stores per-episode files (screenshots + .pkl
        # a11y trees) rather than a single parquet. Confirm with --inspect.
    )
    print(f"Downloaded parsed AndroidControl ({repo}) to {local}", flush=True)
    print(
        "NEXT: run `--inspect` to confirm the on-disk record schema before "
        "wiring data/adapters/android_control.py.",
        flush=True,
    )


def inspect(path: Path, limit: int = 2) -> None:
    """Best-effort schema dump so you can confirm ASSUMPTIONs against real data.

    This deliberately makes NO strong assumptions: it tries parquet/json/jsonl
    first (HF datasets), then falls back to listing .pkl / .png layout.
    """
    path = Path(path)
    print(f"=== Inspecting {path} ===", flush=True)

    # Try HF `datasets` first (works for parquet / arrow / jsonl loaders).
    try:
        from datasets import load_dataset

        ds = load_dataset(str(path))
        for split, d in ds.items():
            print(f"[datasets] split={split} rows={len(d)}")
            print(f"[datasets] features={json.dumps(list(d.features.keys()))}")
            for i in range(min(limit, len(d))):
                row = d[i]
                preview = {
                    k: (f"<{type(v).__name__} len={len(v)}>" if hasattr(v, "__len__")
                        and not isinstance(v, str) else v)
                    for k, v in row.items()
                }
                print(f"[datasets] row[{i}] = {json.dumps(preview, default=str)[:1200]}")
        return
    except Exception as exc:  # noqa: BLE001 - inspection is best-effort
        print(f"[datasets] could not load as a HF dataset ({exc!r}); listing files.")

    # Fallback: directory listing + first pickle/json peek.
    files = sorted(path.rglob("*"))[:50]
    for f in files:
        if f.is_file():
            print(f"  {f.relative_to(path)}  ({f.stat().st_size} bytes)")
    pkls = list(path.rglob("*.pkl"))[:1]
    if pkls:
        import pickle

        with open(pkls[0], "rb") as fh:
            obj = pickle.load(fh)
        print(f"[pkl] {pkls[0].name} -> type={type(obj).__name__}")
        if isinstance(obj, (list, tuple)) and obj:
            print(f"[pkl] first element keys: "
                  f"{list(obj[0].keys()) if isinstance(obj[0], dict) else type(obj[0])}")
        elif isinstance(obj, dict):
            print(f"[pkl] keys: {list(obj.keys())}")
    jsons = list(path.rglob("*.json"))[:1] + list(path.rglob("*.jsonl"))[:1]
    for j in jsons:
        head = j.read_text(encoding="utf-8")[:1000]
        print(f"[json] {j.name} head:\n{head}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--route", choices=["gcs", "hf", "hf-smolagents", "splits"], default="hf",
                        help="gcs=original TFRecords; hf=parsed mirror (recommended first); "
                             "splits=official splits.json only.")
    parser.add_argument("--out", type=Path, default=Path("data/AndroidControl"))
    parser.add_argument("--inspect", type=Path, default=None,
                        help="Dump the on-disk schema of an already-downloaded dir.")
    parser.add_argument("--verify-only", dest="verify_only", type=Path, default=None,
                        help="Alias of --inspect: do NOT download; summarize + schema-dump a dir.")
    args = parser.parse_args()

    target = args.inspect if args.inspect is not None else args.verify_only
    if target is not None:
        files = [f for f in Path(target).rglob("*") if f.is_file()] if Path(target).exists() else []
        total = sum(f.stat().st_size for f in files)
        print(f"[verify] dir={target}  files={len(files)}  total_size={total / 1e9:.3f} GB", flush=True)
        inspect(target)
        return

    if args.route == "gcs":
        download_gcs(args.out)
    elif args.route == "hf":
        download_hf(args.out, HF_PARSED_REPO)
        download_splits(args.out)
    elif args.route == "hf-smolagents":
        download_hf(args.out, HF_SMOLAGENTS_REPO)
        download_splits(args.out)
    elif args.route == "splits":
        download_splits(args.out)


if __name__ == "__main__":
    main()
