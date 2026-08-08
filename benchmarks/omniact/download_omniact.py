"""Download the OmniACT benchmark.

This module is an offline-RLVR *generalization*
benchmark adapter helper.  It only downloads + lays out the raw OmniACT files;
the trajectory_data contract is built in ``data/adapters/omniact.py``.

==================================================================
WHAT OMNIACT IS  (verified 2026-05, sources cited at bottom)
==================================================================
OmniACT (Kapoor et al., ECCV 2024; arXiv:2402.17553) is a dataset + benchmark
for *generating executable PyAutoGUI programs* from a natural-language task and
a single UI screenshot, across desktop (macOS / Linux / Windows) and web apps.

  * 9,802 human-labeled task instances.
  * Split: train 6,789 / val 992 / test 2,021.
  * ~60+ applications (22 macOS, 8 Linux, 8 Windows, 27 websites).
  * GOLD output = a short PyAutoGUI script (1..k lines), e.g.
        pyautogui.click(720, 540)
        pyautogui.write("hello", interval=0.1)
        pyautogui.hotkey("ctrl", "s")
  * Largely SINGLE-STEP: most tasks are one screenshot -> one script, where the
    script itself may contain several pyautogui calls.  We model the *whole
    script* as ONE trajectory step (see adapter docstring).

==================================================================
HOST + DOWNLOAD METHOD  (verified)
==================================================================
HuggingFace dataset repo: ``Writer/omniact``  (repo_type="dataset").
  https://huggingface.co/datasets/Writer/omniact

The HF dataset *viewer* is broken on purpose: train/val/test.json are JSON
objects keyed by integer-strings ("0","1",...), NOT HF "records", so
``datasets.load_dataset("Writer/omniact")`` raises FeaturesError.  We therefore
download the raw files with ``huggingface_hub`` and read the JSON ourselves.

Repo file layout (verified from the HF "files" tab):
  README.md            (1.69 kB)
  combined.json        (3.78 MB)   index of ALL tasks
  train.json           (2.62 MB)   index, dict "0".."6788"
  val.json             (381 kB)    index
  test.json            (777 kB)    index
  data.zip             (259 MB)    screenshots + task .txt + box metadata
  annotation.zip       (145 MB)    bounding-box annotations
  ocr.zip / detact_color.zip / detact_icon.zip   auxiliary detectors (optional)
  eval.py              (6.12 kB)   official metric (sequence + action score)
  split.py             (2.94 kB)   split utility

Each index entry (e.g. train.json["0"]) is:
  {
    "task":  "data/tasks/web/asics/task_1.30.txt",   # NL task + gold script
    "image": "data/data/web/asics/screen_1.png",      # screenshot
    "ocr":   "ocr/web/asics/screen_1.json",
    "color": "detact_color/web/asics/screen_1.json",
    "icon":  "detact_icon/web/asics/screen_1.json",
    "box":   "data/metadata/web/boxes/asics/screen_1.json"  # bbox metadata
  }
  -> these are paths RELATIVE to the extracted repo root.  data.zip extracts to
     a top-level ``data/`` dir, so after extraction the paths resolve directly.

task_*.txt format (verified via eval.py, which does ``read().split('\n')[2:]``):
  line 0:  the natural-language task description (a "Task: ..." header line)
  line 1:  a script header line (e.g. "Output Script:")
  line 2+: the PyAutoGUI script, one ``pyautogui.<fn>(...)`` call per line.
  # ASSUMPTION: exact text of lines 0/1 (whether prefixed "Task:" / "Output
  # Script:") is inferred from eval.py's [2:] slice, not byte-verified here.
  # Print a few task files after download to confirm the slice.

box_*.json format (verified via eval.py get_bounds):
  { "<elem_id>": {"top_left":[x,y], "bottom_right":[x,y]}, ... }
  used only for evaluation (coordinate-tolerance), never fed to the model.

==================================================================
LICENSE  (ambiguous — verify before redistribution)
==================================================================
  * HF dataset card metadata: license = MIT.
  * ECCV 2024 paper / project text: "CC BY 4.0" is also cited in some mirrors.
  These disagree.  # ASSUMPTION: treat as research-use; verify the authoritative
  license on the HF card + paper before any redistribution.

==================================================================
OFFICIAL METRIC  (verified from eval.py — implemented in rewards/omniact.py)
==================================================================
  sample_weight = len(gold_script) - 0.9
  seq_match_flag = 1 iff (#pred lines == #gold lines) AND every action *type*
                   (the token after "pyautogui." before "(") matches in order.
  Sequence Score (SS) = sum(seq_match_flag * sample_weight) / sum(sample_weight)
  Action Score  (AS) = sum(max(seq_match_flag
                              - click_penalty - press_penalty - write_penalty, 0)
                           * sample_weight) / sum(sample_weight)
    click_penalty per click = (1/len) * dynamic_dirichlet_l2_penalty(tl,br,px,py)
      where penalty = 1 - mu/(mu + dist),
            mu = diag(box) = sqrt(len_x^2 + len_y^2),
            dist = L2 from click point to the box EDGE (0 if inside the box).
    press_penalty per press/hotkey = (1/len) if keys mismatch (set compare).
    write_penalty per write = (1/len) * (1 - BLEU(gold_text, pred_text, w=(.5,.5))).

==================================================================
SOURCES
==================================================================
  * https://huggingface.co/datasets/Writer/omniact            (host, files, license)
  * https://huggingface.co/datasets/Writer/omniact/blob/main/eval.py   (metric)
  * https://arxiv.org/abs/2402.17553  /  https://arxiv.org/html/2402.17553v1  (paper)
  * https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08538.pdf (ECCV camera-ready)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

HF_REPO_ID = "Writer/omniact"
HF_REPO_TYPE = "dataset"

# Small index + script files we pull individually (no need to extract).
SMALL_FILES = [
    "README.md",
    "combined.json",
    "train.json",
    "val.json",
    "test.json",
    "eval.py",
    "split.py",
]

# Zip archives that must be extracted so the relative paths inside the
# train/val/test indices resolve (``data/...``, ``ocr/...`` etc.).
ZIP_FILES = {
    "data.zip": "REQUIRED",          # screenshots + task .txt + box metadata
    "annotation.zip": "REQUIRED",    # bounding-box annotations referenced by box paths
    "ocr.zip": "OPTIONAL",           # OCR detector output (only if you add OCR to the prompt)
    "detact_color.zip": "OPTIONAL",
    "detact_icon.zip": "OPTIONAL",
}


def _require_hf_hub():
    try:
        from huggingface_hub import hf_hub_download  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment guard
        raise SystemExit(
            "huggingface_hub is required: pip install huggingface_hub\n"
            "(do NOT use datasets.load_dataset for this repo — its JSON is "
            "keyed by integer strings and the HF viewer raises FeaturesError.)"
        ) from exc


def download(out_dir: str, include_optional: bool = False, extract: bool = True) -> str:
    """Download OmniACT raw files into ``out_dir`` and (optionally) extract zips.

    Returns the absolute repo-root path that the index file paths are relative to.
    """

    _require_hf_hub()
    from huggingface_hub import hf_hub_download

    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[omniact] downloading {HF_REPO_ID} -> {out_root}", flush=True)

    for fname in SMALL_FILES:
        local = hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type=HF_REPO_TYPE,
            filename=fname,
            local_dir=str(out_root),
        )
        print(f"[omniact]   fetched {fname} -> {local}", flush=True)

    for zname, tier in ZIP_FILES.items():
        if tier == "OPTIONAL" and not include_optional:
            print(f"[omniact]   skip optional {zname} (use --include-optional)", flush=True)
            continue
        local = hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type=HF_REPO_TYPE,
            filename=zname,
            local_dir=str(out_root),
        )
        print(f"[omniact]   fetched {zname} -> {local}", flush=True)
        if extract:
            print(f"[omniact]   extracting {zname} ...", flush=True)
            with zipfile.ZipFile(local, "r") as zf:
                zf.extractall(out_root)

    print(
        "[omniact] done. Index files (train/val/test.json) hold paths RELATIVE to:\n"
        f"          {out_root}\n"
        "          Pass this as `data_path` to OmniACTDataset.",
        flush=True,
    )
    _download_hint(out_root)
    return str(out_root)


def _download_hint(out_root: Path) -> None:
    """Print a quick self-check so the operator can eyeball the layout."""

    train = out_root / "train.json"
    data_dir = out_root / "data"
    print("[omniact] post-download checklist:", flush=True)
    print(f"  - train.json exists: {train.exists()}", flush=True)
    print(f"  - data/ extracted:   {data_dir.exists()}", flush=True)
    print(
        "  - confirm a task .txt: open data/tasks/.../task_*.txt and verify "
        "line0=task desc, line1=script header, line2+=pyautogui calls",
        flush=True,
    )
    print(
        "  - confirm a box json: data/metadata/.../*.json maps "
        "elem_id -> {top_left,bottom_right}",
        flush=True,
    )


def verify_only(out_root: str) -> None:
    """No download: summarize an existing OmniACT dir + dump the first task/box schema."""

    root = Path(out_root)
    if not root.exists():
        print(f"[verify] MISSING: {root} does not exist.", file=sys.stderr)
        sys.exit(2)
    files = [f for f in root.rglob("*") if f.is_file()]
    total = sum(f.stat().st_size for f in files)
    print(f"=== OmniACT --verify-only: {root} ===", flush=True)
    print(f"[verify] files={len(files)}  total_size={total / 1e9:.3f} GB", flush=True)
    for name in ("train.json", "val.json", "test.json"):
        p = root / name
        print(f"[verify] {name} exists: {p.exists()}", flush=True)
        if p.exists():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                keys = list(obj.keys())[:1] if isinstance(obj, dict) else type(obj).__name__
                print(f"[verify]   {name}: top type={type(obj).__name__}, sample index key={keys}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[verify]   {name}: could not parse ({exc!r})", flush=True)
    _download_hint(root)
    print("[verify] CONFIRM: task .txt line layout + box json key names match the "
          "'# ASSUMPTION' notes in data/adapters/omniact.py before scoring.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OmniACT (desktop benchmark).")
    parser.add_argument(
        "--out-dir",
        default=os.environ.get("OMNIACT_DIR", "data/omniact"),
        help="Where to download + extract OmniACT (becomes OmniACTDataset.data_path).",
    )
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Also download ocr/detact_color/detact_icon zips.",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Download zips but do not extract them.",
    )
    parser.add_argument(
        "--verify-only",
        dest="verify_only",
        default=None,
        help="Do NOT download; summarize + schema-check an existing OmniACT dir.",
    )
    args = parser.parse_args()
    if args.verify_only is not None:
        verify_only(args.verify_only)
        return
    download(args.out_dir, include_optional=args.include_optional, extract=not args.no_extract)


if __name__ == "__main__":
    main()
