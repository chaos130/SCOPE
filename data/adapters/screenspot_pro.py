"""ScreenSpot-Pro adapter -> generic single-step trajectory contract."""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

from data.budget import load_budgets, make_state_uid, pool_slice, resolve_budget, scaled_image, screenspot_scale
from prompts.screenspot_pro import SCREENSPOT_PRO_POLICY_SYSTEM, build_screenspot_pro_prompt
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer


class ScreenSpotProDataset(Dataset):
    """Load ScreenSpot-Pro annotations as single-click visual grounding tasks."""

    def __init__(
        self,
        data_path: str,
        split_file: str = "annotations/*.json",
        hf_split: str = "train",
        tokenizer: PreTrainedTokenizer | None = None,
        max_prompt_length: int = 2048,
        truncation: str = "right",
        budget_file: str | None = None,
        budget_level: int | None = None,
        budget_default: str = "full",
        budget_cache_dir: str | None = None,
        max_examples: int | None = None,
        example_offset: int = 0,
    ) -> None:
        self.root = Path(data_path).expanduser().resolve()
        self.hf_split = hf_split
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        # Challenger-curriculum image budgets: per-state budgets (budget_file)
        # apply to the train split only; a uniform budget_level applies on any split.
        self.budget_level = int(budget_level) if budget_level is not None else None
        self.budget_default = budget_default
        self.budget_cache_dir = budget_cache_dir or str(self.root / "_budget_cache")
        self._budgets = load_budgets(budget_file) if hf_split == "train" else {}
        self._drop_unbudgeted = budget_default == "drop" and bool(self._budgets)
        records = self._load_records(split_file)
        # Keep the ORIGINAL enumeration index alongside each record: the
        # `screenspot_pro_{index}` task_uid fallback must survive filtering.
        indexed = list(enumerate(records))
        if self._drop_unbudgeted:
            indexed = [
                (i, r)
                for i, r in indexed
                if make_state_uid("screenspot_pro", str(r.get("id") or f"screenspot_pro_{i}"), 0)
                in self._budgets
            ]
        indexed = pool_slice(indexed, example_offset, max_examples, self._drop_unbudgeted)
        self.records = [r for _, r in indexed]
        self.record_indices = [i for i, _ in indexed]
        print(f"Loaded ScreenSpot-Pro {hf_split}: {len(self.records)} examples", flush=True)

    def _load_records(self, split_file: str) -> list[dict[str, Any]]:
        pattern = str(self.root / split_file)
        paths = sorted(glob.glob(pattern))
        if not paths:
            candidate = self.root / split_file
            if candidate.exists():
                paths = [str(candidate)]
        if not paths:
            raise FileNotFoundError(f"No ScreenSpot-Pro annotation files matched: {pattern}")

        records: list[dict[str, Any]] = []
        for path in paths:
            with open(path, encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, list):
                raise ValueError(f"Expected list in {path}, got {type(data).__name__}")
            for row in data:
                if isinstance(row, dict):
                    row = dict(row)
                    row["_annotation_file"] = str(Path(path).relative_to(self.root))
                    records.append(row)
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        trajectory_data = self._build_trajectory_data(self.record_indices[index], record)
        return {
            "ground_truth": json.dumps(trajectory_data["gold_trajectory"], ensure_ascii=False),
            "trajectory_data": trajectory_data,
        }

    def _image_path(self, record: dict[str, Any]) -> str:
        img_filename = str(record["img_filename"])
        # HF layout: annotations use subdirs (app_platform/foo.png) but blobs live
        # flat under data/. Prefer images/ when present (partial mirrors).
        candidates = [
            self.root / "images" / img_filename,
            self.root / "data" / Path(img_filename).name,
        ]
        for image_path in candidates:
            if image_path.exists():
                return str(image_path)
        raise FileNotFoundError(
            f"ScreenSpot-Pro image not found for {img_filename!r}; tried: "
            + ", ".join(str(p) for p in candidates)
        )

    @staticmethod
    def _bbox_xyxy(record: dict[str, Any]) -> list[float]:
        bbox = record.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            raise ValueError(f"Invalid ScreenSpot-Pro bbox: {bbox!r}")
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Expected xyxy bbox, got: {bbox!r}")
        return [x1, y1, x2, y2]

    def _build_trajectory_data(self, index: int, record: dict[str, Any]) -> dict[str, Any]:
        bbox = self._bbox_xyxy(record)
        task_uid = str(record.get("id") or f"screenspot_pro_{index}")
        image_path = self._image_path(record)
        b = resolve_budget(
            self._budgets,
            make_state_uid("screenspot_pro", task_uid, 0),
            self.budget_level,
            "screenspot_pro",
        )
        rec = record
        if b is not None and b < 16:
            # Downscale the WHOLE state (image, prompt img_size, gold bbox/center)
            # into one consistent coordinate frame; the reward needs no changes.
            # img_size makes the scale relative to the processor-clamped baseline
            # (see screenspot_scale) so budget levels stay distinct after
            # process_image re-clamps into [min_pixels, max_pixels].
            scale = screenspot_scale(b, 16, record.get("img_size"))
            image_path = scaled_image(image_path, scale, self.budget_cache_dir)
            bbox = [v * scale for v in bbox]
            rec = dict(record)
            size = record.get("img_size")
            if isinstance(size, (list, tuple)) and len(size) >= 2:
                rec["img_size"] = [round(size[0] * scale), round(size[1] * scale)]
        cx = int(round((bbox[0] + bbox[2]) / 2.0))
        cy = int(round((bbox[1] + bbox[3]) / 2.0))
        state_prompt = build_screenspot_pro_prompt(rec)
        seq_target = f"Click: {cx}, {cy}"

        operation = {
            "op": "CLICK_POINT",
            "x": cx,
            "y": cy,
            "bbox": bbox,
            "bbox_format": "xyxy",
            "img_size": rec.get("img_size"),
        }
        step_payload = {
            "step_index": 0,
            "action_uid": f"{task_uid}_step0",
            "previous_actions": [],
            "candidate_ids": [],
            "tree_repr": "",
            "state_prompt": state_prompt,
            "system_prompt": SCREENSPOT_PRO_POLICY_SYSTEM,
            "choices": [],
            "pos_ids": [],
            "operation": operation,
            "target_action": "CLICK_POINT",
            "seq_target": seq_target,
            "valid_positive": True,
            "image_path": image_path,
            "multi_modal_data": {"images": [image_path]},
            "instruction": record.get("instruction", ""),
            "application": record.get("application"),
            "platform": record.get("platform"),
            "ui_type": record.get("ui_type"),
            "group": record.get("group"),
        }
        gold_trajectory = [
            {
                "step_index": 0,
                "action_uid": step_payload["action_uid"],
                # Gold_trajectory was missing "pos_ids", which the shared
                # trajectory_data contract expects (see mind2web/omniact/android_control
                # adapters). ScreenSpot-Pro is coordinate-click with no discrete element
                # ids, so this is [] -- matching step_payload["pos_ids"] above.
                "pos_ids": [],
                "operation": operation,
                "target_action": "CLICK_POINT",
                "seq_target": seq_target,
                "valid_positive": True,
            }
        ]
        return {
            "annotation_id": task_uid,
            "website": record.get("application") or "screenspot_pro",
            "domain": record.get("platform"),
            "subdomain": record.get("group"),
            "confirmed_task": record.get("instruction", ""),
            "gold_action_reprs": [seq_target],
            "steps": [step_payload],
            "gold_trajectory": gold_trajectory,
            "previous_action_source": "gold",
            "previous_k": 0,
            "system_prompt": SCREENSPOT_PRO_POLICY_SYSTEM,
            "benchmark": "screenspot_pro",
        }
