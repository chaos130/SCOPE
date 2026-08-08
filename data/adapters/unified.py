"""Unified adapter: concatenation of the four benchmark adapters (train and val)."""

from __future__ import annotations

import bisect
from importlib import import_module
from pathlib import Path
from typing import Any, Optional

from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

_BENCH_SPECS = {
    "mind2web": {
        "module": "data.adapters.mind2web_trajectory", "cls": "Mind2WebTrajectoryDataset",
        "subdir": "Mind2Web/data",
        "train_files": "train/train_0.json", "val_files": "test_task/test_task_0.json",
        "kwargs": {"candidate_source": "ranked", "top_k": 50, "max_candidates": 20,
                   "previous_k": 5, "keep_html_brackets": False, "task_filter": "none",
                   "previous_action_source": "gold"},
    },
    "android_control": {
        "module": "data.adapters.android_control", "cls": "AndroidControlDataset",
        "subdir": "AndroidControl",
        "train_files": "parsed_android_control.jsonl", "val_files": "parsed_android_control.jsonl",
        "kwargs": {"instruction_level": "low", "max_elements": 60, "include_invisible": False,
                   "previous_k": 5, "previous_action_source": "gold", "task_filter": "none"},
    },
    "omniact": {
        "module": "data.adapters.omniact", "cls": "OmniACTDataset",
        "subdir": "omniact", "train_files": "train.json", "val_files": "val.json",
        "kwargs": {"observation_source": "box", "max_elements": 80},
    },
    "screenspot_pro": {
        "module": "data.adapters.screenspot_pro", "cls": "ScreenSpotProDataset",
        "subdir": "ScreenSpot-Pro",
        "train_files": "annotations/*_windows.json", "val_files": "annotations/*_macos.json",
        "kwargs": {},
    },
}


class UnifiedTrajectoryDataset(Dataset):
    """Concatenate the leaf benchmark adapters behind one dataset index.

    Leaf items already carry their leaf ``benchmark`` tag and ``annotation_id``,
    so state_uids, the val uid, reward routing, and the mixed text/image rollout
    all work unchanged; ``__getitem__`` just delegates to the owning leaf.
    """

    def __init__(
        self,
        data_path: str,                       # the benchmarks ROOT (= DATA_ROOT, e.g. ../data)
        split_file: str,                      # ignored (per-bench files come from _BENCH_SPECS)
        tokenizer: PreTrainedTokenizer,
        hf_split: str = "train",
        max_prompt_length: int = 2048,
        truncation: str = "right",
        benchmarks: str = "mind2web,android_control,omniact,screenspot_pro",
        score_file: Optional[str] = None,
        budget_file: Optional[str] = None,
        budget_level: Optional[int] = None,
        budget_default: str = "full",
        max_examples: int | None = None,      # cap applies PER sub-dataset
        example_offset: int = 0,             # round offset, PER sub-dataset
        **_ignored: Any,
    ) -> None:
        root = Path(data_path)
        self.hf_split = hf_split
        self.datasets: list[tuple[str, Dataset]] = []
        for name in [part.strip() for part in benchmarks.split(",") if part.strip()]:
            if name not in _BENCH_SPECS:
                raise ValueError(f"Unsupported unified benchmark: {name}")
            spec = _BENCH_SPECS[name]
            dataset_class = getattr(import_module(spec["module"]), spec["cls"])
            # Budget kwargs pass straight through: each leaf clamps budget_level to
            # its own levels and, in drop-mode, keeps only its own state_uid keys.
            leaf_kwargs: dict[str, Any] = dict(
                data_path=str(root / spec["subdir"]),
                split_file=spec["train_files" if hf_split == "train" else "val_files"],
                hf_split=hf_split,
                tokenizer=tokenizer,
                max_prompt_length=max_prompt_length,
                truncation=truncation,
                budget_file=budget_file,
                budget_level=budget_level,
                budget_default=budget_default,
                max_examples=max_examples,
                example_offset=example_offset,
                **spec["kwargs"],
            )
            if name == "mind2web":
                leaf_kwargs["score_file"] = score_file or str(root / "Mind2Web/src/scores_all_data.pkl")
            self.datasets.append((name, dataset_class(**leaf_kwargs)))

        # _offsets[j] = first global index of leaf j (prefix sums; empty leaves allowed).
        self._offsets = [0]
        for _, dataset in self.datasets:
            self._offsets.append(self._offsets[-1] + len(dataset))
        counts = ", ".join(f"{name}={len(dataset)}" for name, dataset in self.datasets)
        print(f"Loaded unified {hf_split}: {self._offsets[-1]} items ({counts})", flush=True)

    def __len__(self) -> int:
        return self._offsets[-1]

    def __getitem__(self, index: int) -> dict[str, Any]:
        leaf = bisect.bisect_right(self._offsets, index) - 1
        return self.datasets[leaf][1][index - self._offsets[leaf]]
