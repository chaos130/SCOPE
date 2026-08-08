#!/usr/bin/env python3
"""Download ScreenSpot-Pro (zero-shot OOD grounding benchmark).

============================  STATUS  ============================
Eval-only benchmark (never trained on).
ScreenSpot-Pro is used as a held-out, zero-shot generalization stress test:
"does the compressed cheap route still GROUND out of distribution?".  It is a
pure GUI-grounding benchmark (instruction + screenshot -> target bbox), NOT a
step-level action-prediction trajectory, so it does NOT get a training adapter.
It only needs (1) this downloader and (2) a thin eval loader (added later) that
feeds each (image, instruction) through the cheap + full routes and scores a
click against the gold bbox (hit iff predicted point falls inside the box).
=================================================================

WHAT IS SCREENSPOT-PRO
----------------------
ScreenSpot-Pro (Li et al., 2025, "ScreenSpot-Pro: GUI Grounding for Professional
High-Resolution Computer Use") is a deliberately HARD out-of-distribution
grounding set: 1,581 authentic high-resolution screenshots across 23 professional
applications in 5 industries (Development, Creative, CAD, Scientific, Office) and
3 operating systems, each annotated with a natural-language instruction and a
precise target bounding box.  Targets are small relative to the huge screens, so
SOTA grounding accuracy is very low (~tens of percent) -- exactly why it is a
good generalization probe.

PER-RECORD SCHEMA (ScreenSpot family; confirm with --verify-only):
  img_filename : str     # screenshot file under images/
  instruction  : str     # natural-language target description
  bbox         : list[4] # [x1, y1, x2, y2] in PIXELS on the full-res screenshot
  # ASSUMPTION: ScreenSpot-Pro uses [x1,y1,x2,y2] (xyxy). Some ScreenSpot mirrors
  # use [x,y,w,h] (xywh). VERIFY with --verify-only before scoring a click hit.
  data_type    : str     # "text" | "icon"
  application  : str      group: str      ui_type: str      platform: str

LICENSE: per the dataset card (Apache-2.0 on the authors' repo). Verify before redistribution.

SOURCES (retrieved 2026-05):
  * Authors' HF dataset (PRIMARY):  https://huggingface.co/datasets/likaixin/ScreenSpot-Pro
  * Authors' GitHub (loader + metric): https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding
  * Voxel51 mirror (FALLBACK):       https://huggingface.co/datasets/Voxel51/ScreenSpot-Pro

Run:
  python benchmarks/screenspot_pro/download_screenspot_pro.py --route hf  --out data/ScreenSpot-Pro
  python benchmarks/screenspot_pro/download_screenspot_pro.py --verify-only data/ScreenSpot-Pro
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Verified hosts (primary = authors; fallback = Voxel51 mirror).
HF_PRIMARY = "likaixin/ScreenSpot-Pro"
HF_FALLBACK = "Voxel51/ScreenSpot-Pro"


def _summarize_dir(path: Path) -> None:
    """Print file count + total size + top-level layout (the self-verification header)."""

    files = [f for f in path.rglob("*") if f.is_file()]
    total = sum(f.stat().st_size for f in files)
    print(f"[verify] dir={path}")
    print(f"[verify] files={len(files)}  total_size={total / 1e9:.3f} GB")
    top = sorted({f.relative_to(path).parts[0] for f in files if f.relative_to(path).parts})
    print(f"[verify] top-level entries: {top}")
    # Surface the data files most likely to hold the records.
    for pat in ("*.json", "*.jsonl", "*.parquet", "*.csv"):
        hits = sorted(path.rglob(pat))[:6]
        for h in hits:
            print(f"[verify]   {pat}: {h.relative_to(path)}  ({h.stat().st_size} bytes)")


def _dump_first_record(path: Path, limit: int = 2) -> None:
    """Best-effort first-record schema dump so you can confirm the bbox format etc."""

    # Preferred: load via HF datasets (handles parquet/json/imagefolder loaders).
    try:
        from datasets import load_dataset

        ds = load_dataset(str(path))
        for split, d in ds.items():
            print(f"[schema] split={split} rows={len(d)} features={list(d.features.keys())}")
            for i in range(min(limit, len(d))):
                row = {
                    k: (f"<{type(v).__name__} len={len(v)}>"
                        if hasattr(v, "__len__") and not isinstance(v, str) else v)
                    for k, v in d[i].items()
                }
                print(f"[schema] row[{i}] = {json.dumps(row, default=str)[:1200]}")
        return
    except Exception as exc:  # noqa: BLE001 - verification is best-effort
        print(f"[schema] not a HF-loadable dir ({exc!r}); falling back to raw json peek.")

    # Fallback: peek the first json/jsonl record directly.
    for pat in ("*.json", "*.jsonl"):
        for j in sorted(path.rglob(pat))[:1]:
            txt = j.read_text(encoding="utf-8")
            try:
                obj = json.loads(txt)
                rec = obj[0] if isinstance(obj, list) and obj else obj
            except json.JSONDecodeError:  # jsonl
                rec = json.loads(txt.splitlines()[0])
            keys = list(rec.keys()) if isinstance(rec, dict) else type(rec).__name__
            print(f"[schema] {j.name}: first-record keys = {keys}")
            print(f"[schema] {j.name}: first record = {json.dumps(rec, default=str)[:1200]}")
            return
    print("[schema] no json/jsonl found to peek; inspect the dir manually.", file=sys.stderr)


def verify_only(path: Path) -> None:
    """No download: confirm an already-present ScreenSpot-Pro dir + dump its schema."""

    path = Path(path)
    if not path.exists():
        print(f"[verify] MISSING: {path} does not exist.", file=sys.stderr)
        sys.exit(2)
    print(f"=== ScreenSpot-Pro --verify-only: {path} ===", flush=True)
    _summarize_dir(path)
    _dump_first_record(path)
    print("[verify] CONFIRM: bbox format is [x1,y1,x2,y2] (xyxy) in full-res pixels "
          "before scoring click hits. See the '# ASSUMPTION' note in this file.", flush=True)


def download_hf(out_dir: Path, repo: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub not installed. Run: pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)
    local = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(out_dir))
    print(f"[screenspot_pro] downloaded {repo} -> {local}", flush=True)
    print("[screenspot_pro] NEXT: run --verify-only to confirm schema + bbox format.", flush=True)
    _summarize_dir(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--route", choices=["hf", "hf-fallback"], default="hf",
                        help="hf=authors' likaixin/ScreenSpot-Pro; hf-fallback=Voxel51 mirror.")
    parser.add_argument("--out", type=Path, default=Path("data/ScreenSpot-Pro"))
    parser.add_argument("--verify-only", dest="verify_only", type=Path, default=None,
                        help="Do NOT download; summarize + schema-dump an existing dir.")
    args = parser.parse_args()

    if args.verify_only is not None:
        verify_only(args.verify_only)
        return

    repo = HF_PRIMARY if args.route == "hf" else HF_FALLBACK
    try:
        download_hf(args.out, repo)
    except Exception as exc:  # noqa: BLE001
        print(f"[screenspot_pro] route '{args.route}' failed ({exc!r}). "
              f"Retry with --route {'hf-fallback' if args.route == 'hf' else 'hf'}.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
