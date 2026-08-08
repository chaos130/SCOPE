#!/usr/bin/env python3
"""Download Mind2Web into the repo-relative layout used by this project.

Default output:
  data/Mind2Web/
    data/train/*.json
    data/test_task/*.json
    data/test_website/*.json
    data/test_domain/*.json
    src/scores_all_data.pkl

The upstream test archive is password-protected; the public password from the
Mind2Web README is used by default.  Do not redistribute extracted test files.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

HF_REPO_ID = "osunlp/Mind2Web"
HF_REPO_TYPE = "dataset"
TEST_ZIP_PASSWORD = b"mind2web"


def _require_hf_hub():
    try:
        from huggingface_hub import hf_hub_download  # noqa: F401
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required: pip install huggingface_hub") from exc


def _download_file(filename: str, out_root: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type=HF_REPO_TYPE,
            filename=filename,
            local_dir=str(out_root),
        )
    )


def _extract_test_zip(zip_path: Path, out_root: Path, password: bytes) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_root, pwd=password)


def _normalize_score_file(out_root: Path) -> None:
    src_dir = out_root / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    root_score = out_root / "scores_all_data.pkl"
    target = src_dir / "scores_all_data.pkl"
    if root_score.exists() and root_score.resolve() != target.resolve():
        shutil.copy2(root_score, target)


def _normalize_split_dirs(out_root: Path) -> None:
    """Move test dirs extracted at repo root into the expected data/ layout."""

    data_dir = out_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("test_task", "test_website", "test_domain"):
        src = out_root / name
        dst = data_dir / name
        if not src.exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for path in src.glob("*.json"):
            target = dst / path.name
            if not target.exists():
                shutil.move(str(path), str(target))
        try:
            src.rmdir()
        except OSError:
            pass


def _normalize_layout(out_root: Path) -> None:
    _normalize_split_dirs(out_root)
    _normalize_score_file(out_root)


def _summarize(out_root: Path) -> None:
    print(f"=== Mind2Web: {out_root} ===")
    for rel in (
        "data/train",
        "data/test_task",
        "data/test_website",
        "data/test_domain",
    ):
        path = out_root / rel
        count = len(list(path.glob("*.json"))) if path.exists() else 0
        print(f"[verify] {rel}: exists={path.exists()} json_files={count}")
    score = out_root / "src" / "scores_all_data.pkl"
    print(f"[verify] src/scores_all_data.pkl: exists={score.exists()}")
    sample = out_root / "data" / "train" / "train_0.json"
    if sample.exists():
        rows = json.loads(sample.read_text(encoding="utf-8"))
        first = rows[0] if isinstance(rows, list) and rows else {}
        print(f"[schema] train_0 rows={len(rows) if isinstance(rows, list) else 'unknown'}")
        print(f"[schema] first keys={list(first.keys()) if isinstance(first, dict) else type(first).__name__}")


def download(out_root: Path, password: bytes) -> None:
    _require_hf_hub()
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[mind2web] downloading {HF_REPO_ID} -> {out_root}", flush=True)

    files = [
        "README.md",
        "scores_all_data.pkl",
        "test.zip",
        *[f"data/train/train_{i}.json" for i in range(11)],
    ]
    for filename in files:
        local = _download_file(filename, out_root)
        print(f"[mind2web] fetched {filename} -> {local}", flush=True)

    print("[mind2web] extracting test.zip ...", flush=True)
    _extract_test_zip(out_root / "test.zip", out_root, password=password)
    _normalize_layout(out_root)
    _summarize(out_root)


def verify_only(out_root: Path) -> None:
    if not out_root.exists():
        print(f"[verify] MISSING: {out_root}", file=sys.stderr)
        sys.exit(2)
    _normalize_layout(out_root)
    _summarize(out_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Mind2Web.")
    parser.add_argument("--out", type=Path, default=Path("data/Mind2Web"))
    parser.add_argument("--password", default=TEST_ZIP_PASSWORD.decode("utf-8"))
    parser.add_argument("--verify-only", type=Path, default=None)
    args = parser.parse_args()

    if args.verify_only is not None:
        verify_only(args.verify_only)
        return
    download(args.out, password=args.password.encode("utf-8"))


if __name__ == "__main__":
    main()
