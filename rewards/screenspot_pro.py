"""ScreenSpot-Pro click-point reward."""

from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path
from typing import Any

_DP_PATH = Path(__file__).resolve().parent / "dense_point.py"
_dp_spec = importlib.util.spec_from_file_location("dense_point_reward", _DP_PATH)
assert _dp_spec and _dp_spec.loader
_dp = importlib.util.module_from_spec(_dp_spec)
_dp_spec.loader.exec_module(_dp)
point_dense = _dp.point_dense

REWARD_NAME = "screenspot_pro_click"
REWARD_TYPE = "batch"

W_FORMAT = 0.3
W_ANSWER = 0.7
# REWARD_DENSE recomposition: overall only, answer frozen.
DENSE_W_ANSWER = 0.55
DENSE_W_POINT = 0.15
_DENSE_MODES = ("off", "point", "full")

_CLICK_ANCHORED_RE = re.compile(
    r"Click\s*:\s*\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?",
    re.IGNORECASE,
)
_CLICK_BARE_RE = re.compile(
    r"\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?",
)


def _parse_click(text: str) -> tuple[float, float] | None:
    # Answer-anchored shaping parse: the LAST "Click: x, y" wins, so leading
    # prose coordinates (e.g. resolution text) are never mistaken for the answer.
    # Bare pairs remain a fallback only when no anchored line exists.
    matches = list(_CLICK_ANCHORED_RE.finditer(text or ""))
    if not matches:
        matches = list(_CLICK_BARE_RE.finditer(text or ""))
    if not matches:
        return None
    match = matches[-1]
    return float(match.group(1)), float(match.group(2))


def _click_acc(response: str, bbox: list[float] | None) -> float:
    # Official companion: strict parse REQUIRES the Click: anchor (first match),
    # inclusive bbox containment; no anchored match or no bbox -> 0.0.
    match = _CLICK_ANCHORED_RE.search(response or "")
    if match is None or bbox is None:
        return 0.0
    x, y = float(match.group(1)), float(match.group(2))
    x1, y1, x2, y2 = bbox
    return 1.0 if x1 <= x <= x2 and y1 <= y <= y2 else 0.0


def _categorical_extras(reward_input: dict[str, Any]) -> dict[str, str]:
    step_data = reward_input.get("step_data")
    step_data = step_data if isinstance(step_data, dict) else {}

    def _str(key: str) -> str:
        value = step_data.get(key)
        return "" if value is None else str(value)

    return {
        "_ui_type": _str("ui_type"),
        "_group": _str("group"),
        "_application": _str("application"),
        "_platform": _str("platform"),
    }


def _format_score(response: str, point: tuple[float, float] | None) -> float:
    if point is None:
        return 0.0
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    if len(lines) == 1 and lines[0].lower().startswith("click"):
        return 1.0
    if len(lines) <= 2:
        return 0.8
    return 0.5


def _answer_score(point: tuple[float, float] | None, bbox: list[float]) -> dict[str, float]:
    if point is None:
        return {"click_hit": 0.0, "center_score": 0.0, "answer": 0.0}

    x, y = point
    x1, y1, x2, y2 = bbox
    hit = 1.0 if x1 <= x <= x2 and y1 <= y <= y2 else 0.0
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    diag = max(math.hypot(x2 - x1, y2 - y1), 1.0)
    dist = math.hypot(x - cx, y - cy)
    center_score = 1.0 if dist <= 1.0 else max(0.0, 1.0 - dist / diag)
    answer = 0.8 * hit + 0.2 * center_score
    return {"click_hit": hit, "center_score": center_score, "answer": answer}


def _img_wh(reward_input: dict[str, Any]) -> tuple[float, float] | None:
    images = reward_input.get("images")
    size = getattr(images[0], "size", None) if images else None
    if isinstance(size, (tuple, list)) and len(size) == 2:
        return float(size[0]), float(size[1])
    return None


def _bbox_from_step(reward_input: dict[str, Any]) -> list[float] | None:
    step_data = reward_input.get("step_data")
    if not isinstance(step_data, dict):
        return None
    operation = step_data.get("operation")
    if not isinstance(operation, dict):
        return None
    bbox = operation.get("bbox")
    if not (isinstance(bbox, list) and len(bbox) == 4):
        return None
    return [float(v) for v in bbox]


def compute_score(reward_inputs: list[dict[str, Any]], dense: str = "off") -> list[dict[str, float]]:
    """Compute per-step reward from predicted click coordinate and gold xyxy bbox.

    ``dense`` only recomposes ``overall``; ``point_dense``
    is always emitted as a diagnostic and every other key is mode-invariant.
    """

    if dense is False:  # YAML parses bare `off` as boolean
        dense = "off"
    if dense not in _DENSE_MODES:
        raise ValueError(f"Unknown dense mode: {dense!r} (expected one of {_DENSE_MODES})")

    outputs: list[dict[str, float]] = []
    for reward_input in reward_inputs:
        response = str(reward_input.get("response", ""))
        point = _parse_click(response)
        fmt = _format_score(response, point)
        bbox = _bbox_from_step(reward_input)
        pd = point_dense(point, bbox, _img_wh(reward_input))
        companion = {"click_acc": _click_acc(response, bbox), **_categorical_extras(reward_input)}
        if bbox is None:
            # Previously omitted "center_score", so this branch returned a
            # different key set than the bbox-present branch -> KeyError downstream.
            # Always emit the same keys; fill the missing sub-metric with 0.0.
            # pd is 0.0 here by construction, so overall is mode-invariant.
            outputs.append(
                {
                    "overall": W_FORMAT * fmt,
                    "format": fmt,
                    "answer": 0.0,
                    "click_hit": 0.0,
                    "center_score": 0.0,
                    "point_dense": pd,
                    **companion,
                }
            )
            continue
        ans = _answer_score(point, bbox)
        if dense == "off":
            overall = W_FORMAT * fmt + W_ANSWER * ans["answer"]
        else:  # point/full are identical here: no sequence structure (§9 D-3)
            overall = W_FORMAT * fmt + DENSE_W_ANSWER * ans["answer"] + DENSE_W_POINT * pd
        outputs.append(
            {
                "overall": overall,
                "format": fmt,
                "answer": ans["answer"],
                "click_hit": ans["click_hit"],
                "center_score": ans["center_score"],
                "point_dense": pd,
                **companion,
            }
        )
    return outputs
