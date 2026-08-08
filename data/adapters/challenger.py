"""Challenger adapter: single-step budget-proposal tasks over an underlying benchmark."""

from __future__ import annotations

import json
from importlib import import_module
from typing import Any, Optional

from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from data.budget import b_max_for, levels_for, load_phat, make_state_uid, valid_by_level
from prompts.challenger import build_challenger_prompt, build_challenger_system

_UNDERLYING = {
    "mind2web": ("data.adapters.mind2web_trajectory", "Mind2WebTrajectoryDataset"),
    "android_control": ("data.adapters.android_control", "AndroidControlDataset"),
    "omniact": ("data.adapters.omniact", "OmniACTDataset"),
    "screenspot_pro": ("data.adapters.screenspot_pro", "ScreenSpotProDataset"),
    "unified": ("data.adapters.unified", "UnifiedTrajectoryDataset"),
}


def _best_budget(levels: list[int], b_max: int, phat: dict[str, float], valid: dict[str, bool]) -> int:
    """Argmax_b of frontier * savings (savings_weight = 1.0) over gold-valid levels; label only."""

    best_b, best_r = max(levels), -1.0
    for b in levels:
        p = phat.get(str(b))
        if p is None or not valid.get(str(b), False):
            continue
        r = (1.0 - 2.0 * abs(float(p) - 0.5)) * (1.0 - b / b_max)
        if r > best_r:
            best_b, best_r = b, r
    return best_b


class ChallengerDataset(Dataset):
    """One budget-proposal item per underlying TRAIN state with a phat.json entry."""

    def __init__(
        self,
        data_path: str,
        split_file: str,
        tokenizer: PreTrainedTokenizer,
        hf_split: str = "train",
        max_prompt_length: int = 2048,
        truncation: str = "right",
        underlying: str = "mind2web",
        phat_file: Optional[str] = None,
        val_mode: str = "monitor",
        score_file: Optional[str] = None,
        max_examples: int | None = None,
        example_offset: int = 0,
        **_ignored: Any,
    ) -> None:
        if underlying not in _UNDERLYING:
            raise ValueError(f"Unsupported challenger underlying: {underlying}")
        self.underlying = underlying
        self.phat = load_phat(phat_file)
        if not self.phat:
            raise ValueError("challenger requires phat_file (run the sweep first)")

        module_name, class_name = _UNDERLYING[underlying]
        dataset_class = getattr(import_module(module_name), class_name)
        # Always the TRAIN states: the challenger is defined over the swept train
        # split (the engine points VAL_FILES at the same file for BENCHMARK=challenger).
        underlying_kwargs: dict[str, Any] = dict(
            data_path=data_path,
            split_file=split_file,
            hf_split="train",
            tokenizer=tokenizer,
            max_prompt_length=max_prompt_length,
            truncation=truncation,
            max_examples=max_examples,
            # Same round slice the sweep used, or the phat uids will not match.
            example_offset=example_offset,
        )
        if underlying == "mind2web" and score_file:
            underlying_kwargs["score_file"] = score_file
        underlying_ds = dataset_class(**underlying_kwargs)

        self.items: list[dict[str, Any]] = []
        for i in range(len(underlying_ds)):
            td = underlying_ds[i]["trajectory_data"]
            leaf = td.get("benchmark", "mind2web")
            for step in td["steps"]:
                uid = make_state_uid(leaf, str(td["annotation_id"]), step["step_index"])
                if uid not in self.phat:
                    continue
                self.items.append(self._build_item(td, step, leaf, uid))

        if hf_split != "train" and val_mode == "monitor":
            self.items = self.items[:: max(1, len(self.items) // 32)][:32]
        print(
            f"Loaded challenger[{underlying}] {hf_split}: {len(self.items)} budget states",
            flush=True,
        )

    def _build_item(self, td: dict[str, Any], step: dict[str, Any], leaf: str, uid: str) -> dict[str, Any]:
        levels = levels_for(leaf)
        bmax = b_max_for(leaf)
        valid = valid_by_level(leaf, step)
        level_strs = {str(b) for b in levels}
        phat = {str(b): float(p) for b, p in self.phat[uid].items() if str(b) in level_strs}
        best_b = _best_budget(levels, bmax, phat, valid)

        step_payload = {
            "step_index": 0,
            "action_uid": uid,
            "previous_actions": [],
            "candidate_ids": [],
            "tree_repr": "",
            "state_prompt": build_challenger_prompt(step["state_prompt"], leaf, levels),
            "system_prompt": build_challenger_system(levels),
            "choices": [],
            "pos_ids": [],
            "operation": {"op": "BUDGET"},
            "target_action": "BUDGET",
            "seq_target": str(best_b),
            "valid_positive": True,
            "challenger_state_uid": uid,
            "challenger_benchmark": leaf,
            "budget_levels": levels,
            "b_max": bmax,
            "phat_by_level": phat,
            "valid_by_level": valid,
        }
        if step.get("multi_modal_data"):
            step_payload["multi_modal_data"] = step["multi_modal_data"]
        if step.get("image_path"):
            step_payload["image_path"] = step["image_path"]

        return {
            "annotation_id": uid,
            "website": td.get("website"),
            "domain": td.get("domain"),
            "subdomain": td.get("subdomain"),
            "confirmed_task": td.get("confirmed_task"),
            "gold_action_reprs": [step_payload["seq_target"]],
            "steps": [step_payload],
            "gold_trajectory": [
                {
                    k: step_payload[k]
                    for k in (
                        "step_index",
                        "action_uid",
                        "pos_ids",
                        "operation",
                        "target_action",
                        "seq_target",
                        "valid_positive",
                    )
                }
            ],
            "previous_action_source": "gold",
            "previous_k": 0,
            "system_prompt": step_payload["system_prompt"],
            "benchmark": "challenger",
        }

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        trajectory_data = self.items[index]
        return {
            "ground_truth": json.dumps(trajectory_data["gold_trajectory"], ensure_ascii=False),
            "trajectory_data": trajectory_data,
        }
