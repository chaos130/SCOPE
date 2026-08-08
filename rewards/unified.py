"""Unified reward: route each row to its leaf benchmark reward by step_data shape."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

REWARD_NAME = "unified_multibench"
REWARD_TYPE = "batch"

_REWARDS_DIR = Path(__file__).resolve().parent


def _load_reward(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, _REWARDS_DIR / fname)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Loaded standalone (no package-relative imports); the trainer loads reward files the same way.
_LEAF_REWARDS = {
    "mind2web": _load_reward("unified_mind2web_reward", "mind2web_trajectory.py"),
    "android_control": _load_reward("unified_android_control_reward", "android_control.py"),
    "omniact": _load_reward("unified_omniact_reward", "omniact.py"),
    "screenspot_pro": _load_reward("unified_screenspot_pro_reward", "screenspot_pro.py"),
}


def _bench_of(reward_input: dict[str, Any]) -> str:
    sd = reward_input.get("step_data") or {}
    if "ac_action" in sd:
        return "android_control"
    ta = sd.get("target_action")
    if ta == "PYAUTOGUI":
        return "omniact"
    if ta == "CLICK_POINT":
        return "screenspot_pro"
    return "mind2web"


def compute_score(reward_inputs: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Group rows by leaf benchmark, score each subgroup with its leaf reward, scatter back.

    Leaf key sets differ per row; the reward manager appends per key and
    ``reduce_metrics`` averages each key over the rows that emit it, so no
    key harmonization is needed here.
    """

    groups: dict[str, list[int]] = {}
    for i, reward_input in enumerate(reward_inputs):
        groups.setdefault(_bench_of(reward_input), []).append(i)

    outputs: list[dict[str, float]] = [{} for _ in reward_inputs]
    for bench, indices in groups.items():
        scores = _LEAF_REWARDS[bench].compute_score([reward_inputs[i] for i in indices])
        for i, score in zip(indices, scores):
            outputs[i] = score
    return outputs
