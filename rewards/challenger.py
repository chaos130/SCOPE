"""Challenger budget reward: frontier x savings on frozen solver success (phat lookup)."""

from __future__ import annotations

import re
from typing import Any

REWARD_NAME = "challenger_budget"
REWARD_TYPE = "batch"

_BUDGET_RE = re.compile(r"budget\s*[:=]?\s*(\d+)", re.IGNORECASE)
_LEADING_INT_RE = re.compile(r"^\s*\(?\s*(\d+)")
_STRICT_LINE_RE = re.compile(r"(?:Budget\s*:\s*)?\d+\.?", re.IGNORECASE)


def _parse_budget(text: str) -> int | None:
    match = _BUDGET_RE.search(text or "")
    if match is None:
        match = _LEADING_INT_RE.match(text or "")
    if match is None:
        return None
    return int(match.group(1))


def _format_score(response: str, b: int | None, levels: list[int]) -> float:
    if b is None or b not in levels:
        return 0.0
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    if lines and _STRICT_LINE_RE.fullmatch(lines[0]):
        return 1.0
    return 0.5


def compute_score(
    reward_inputs: list[dict[str, Any]], savings_weight: float = 1.0
) -> list[dict[str, float]]:
    """Score budget proposals against the frozen solver success table."""

    outputs: list[dict[str, float]] = []
    for reward_input in reward_inputs:
        sd = reward_input.get("step_data") or {}
        levels = list(sd.get("budget_levels") or [])
        b_max = int(sd.get("b_max") or (max(levels) if levels else 1))
        phat = sd.get("phat_by_level") or {}
        valid = sd.get("valid_by_level") or {}
        response = str(reward_input.get("response", ""))
        b = _parse_budget(response)
        fmt = _format_score(response, b, levels)

        if b is None or b not in levels:
            outputs.append(
                {
                    "overall": 0.0,
                    "format": fmt,
                    "frontier": 0.0,
                    "savings": 0.0,
                    "gold_valid": 0.0,
                    "b_norm": 0.0,
                }
            )
            continue

        p = phat.get(str(b))
        ok = bool(valid.get(str(b), False))
        savings = 1.0 - b / b_max
        if p is None or not ok:
            overall = 0.0
            frontier = 0.0
        else:
            frontier = 1.0 - 2.0 * abs(float(p) - 0.5)
            overall = frontier * ((1.0 - savings_weight) + savings_weight * savings)
        outputs.append(
            {
                "overall": overall,
                "format": fmt,
                "frontier": frontier,
                "savings": savings,
                "gold_valid": 1.0 if ok else 0.0,
                "b_norm": b / b_max,
            }
        )
    return outputs
