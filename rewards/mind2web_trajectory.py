"""Mind2Web trajectory step reward.

overall = 0.5*format + 0.5*answer (both [0,1]). format = continuous line-anchored
structural score (no Value-content rules, to avoid double-penalising value_hit);
answer = action/id/value correctness. Continuous format keeps GRPO group std > 0
when answer hits tie. Official companion keys element_acc/op_f1/step_acc/
valid_positive mirror the paper metrics and never feed the advantage.
"""

from __future__ import annotations

import re
import string
from typing import Any, Optional

REWARD_NAME = "mind2web_trajectory_step"
REWARD_TYPE = "batch"

# Weights for the three answer sub-components (must sum to 1.0).
W_ACTION = 0.3
W_ID = 0.4
W_VALUE = 0.3

# Weights for combining the two top-level dimensions.
W_FORMAT = 0.5
W_ANSWER = 0.5

_VALID_ACTIONS = {"CLICK", "SELECT", "TYPE", "NONE"}

# Line-anchored patterns aligned with POLICY_SYSTEM's strict three-line output.
# MULTILINE + ^ avoids matching "Element:" inside free text on another line.
_LINE_FLAGS = re.IGNORECASE | re.MULTILINE
_ELEMENT_LINE_RE = re.compile(r"^Element:\s*(.+)\s*$", _LINE_FLAGS)
# First token only: official postprocess tolerates trailing prose ("Action: CLICK the button").
_ACTION_LINE_RE = re.compile(r"^Action:\s*(\S+)", _LINE_FLAGS)
_VALUE_LINE_RE = re.compile(r"^Value:\s*(.*)\s*$", _LINE_FLAGS)
_SCHEMA_PREFIX_RE = re.compile(r"^(?:Element|Action|Value):", _LINE_FLAGS)
_ID_RE = re.compile(r"id\s*=\s*(\d+)", re.IGNORECASE)

# Linear format penalties (sum capped via clamp).  Tuned so minor diffs break GRPO ties.
_FMT_PENALTY_MISSING_ELEMENT = 0.35
_FMT_PENALTY_MISSING_ACTION = 0.25
_FMT_PENALTY_INVALID_ACTION = 0.20
_FMT_PENALTY_MISSING_ELEMENT_ID = 0.25
_FMT_PENALTY_EXTRA_LINE = 0.08


def _parse_response(text: str) -> dict[str, Optional[str]]:
    """Parse the first line-anchored Element / Action / Value fields."""

    text = text or ""
    element_match = _ELEMENT_LINE_RE.search(text)
    action_match = _ACTION_LINE_RE.search(text)
    value_match = _VALUE_LINE_RE.search(text)

    element_text = element_match.group(1).strip() if element_match else None
    action = action_match.group(1).strip().upper() if action_match else None
    # Value line may be legally absent for CLICK; keep None vs "" distinct for value_hit.
    value = value_match.group(1).strip() if value_match is not None else None

    element_id = None
    if element_text:
        id_match = _ID_RE.search(element_text)
        if id_match:
            element_id = id_match.group(1)
        elif element_text.lower().startswith("none"):
            element_id = "NONE"

    return {
        "element_text": element_text,
        "element_id": element_id,
        "action": action,
        "value": value,
    }


def _gold_from_seq_target(seq_target: Optional[str]) -> dict[str, Optional[str]]:
    """seq_target either looks like the response format, or literally 'None'."""

    if not seq_target or seq_target.strip().lower() == "none":
        return {"element_id": "NONE", "action": "NONE", "value": None}
    parsed = _parse_response(seq_target)
    parsed.setdefault("element_id", None)
    parsed.setdefault("action", None)
    return parsed


def _count_extra_prose_lines(raw_response: str) -> int:
    """Count non-empty lines that are not Element:/Action:/Value: at line start."""

    extra = 0
    for line in raw_response.strip().splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _SCHEMA_PREFIX_RE.match(stripped):
            continue
        extra += 1
    return extra


def _format_score(parsed: dict[str, Optional[str]], raw_response: str) -> float:
    """Continuous structural score in [0, 1]; starts at 1.0 and subtracts per missing field.

    Does *not* judge Value presence or content — that belongs to ``value_hit`` so CLICK/SELECT
    value mistakes are not penalised twice (old plateau returned 0.5 in format *and* 0 in value_hit).
    """

    if not raw_response or not raw_response.strip():
        return 0.0

    score = 1.0
    action = parsed["action"]
    element_id = parsed["element_id"]

    if parsed["element_text"] is None:
        score -= _FMT_PENALTY_MISSING_ELEMENT
    if action is None:
        score -= _FMT_PENALTY_MISSING_ACTION
    elif action not in _VALID_ACTIONS:
        score -= _FMT_PENALTY_INVALID_ACTION
    if element_id is None:
        score -= _FMT_PENALTY_MISSING_ELEMENT_ID

    score -= _FMT_PENALTY_EXTRA_LINE * _count_extra_prose_lines(raw_response)

    return max(0.0, min(1.0, score))


def _normalize_value(value: Optional[str]) -> str:
    return (value or "").strip().lower()


def _pos_id_set(step_data: dict[str, Any]) -> set[str]:
    return {str(p) for p in (step_data.get("pos_ids") or [])}


def _resolve_backend_id(pred_id: Optional[str], step_data: dict[str, Any]) -> Optional[str]:
    """Map a tree-repr id (``id=N``) to its backend_node_id via step choices.

    ``choices[N]`` is ``[backend_node_id, short_repr]`` indexed by the same
    id_mapping order used to render the tree, so position N is the node the
    model referenced.
    """

    choices = step_data.get("choices")
    if pred_id is None or not choices or not str(pred_id).isdigit():
        return None
    index = int(pred_id)
    if 0 <= index < len(choices):
        return str(choices[index][0])
    return None


def _id_hit(pred_id: Optional[str], gold_id: Optional[str], step_data: dict[str, Any]) -> float:
    """Element match crediting ANY positive candidate, not just pos_ids[0]."""

    if not pred_id:
        return 0.0
    if gold_id and pred_id == gold_id:
        return 1.0
    backend = _resolve_backend_id(pred_id, step_data)
    if backend is not None and backend in _pos_id_set(step_data):
        return 1.0
    return 0.0


def _element_acc(pred_id: Optional[str], gold_action: Optional[str], step_data: dict[str, Any]) -> float:
    """Official element accuracy: parsed id resolves to a member of pos_ids."""

    pos_ids = _pos_id_set(step_data)
    if gold_action == "NONE" or not pos_ids or not pred_id or pred_id == "NONE":
        return 0.0
    if step_data.get("choices"):
        backend = _resolve_backend_id(pred_id, step_data)
        return 1.0 if backend is not None and backend in pos_ids else 0.0
    # No choices in step_data (synthetic fixtures): pos_ids share the answer id space.
    return 1.0 if str(pred_id) in pos_ids else 0.0


def _op_string(action: Optional[str], value: Optional[str]) -> str:
    """Official op string: bare ACTION, plus RAW value for TYPE/SELECT."""

    action = action or ""
    value = (value or "").strip()
    if action in {"TYPE", "SELECT"} and value:
        return f"{action} {value}"
    return action


def _token_f1(pred_str: str, gold_str: str) -> float:
    """Official Mind2Web calculate_f1: whitespace token sets, punctuation dropped."""

    pred_tokens = {t for t in pred_str.split() if t not in string.punctuation}
    gold_tokens = {t for t in gold_str.split() if t not in string.punctuation}
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    tp = len(pred_tokens & gold_tokens)
    fp = len(pred_tokens - gold_tokens)
    fn = len(gold_tokens - pred_tokens)
    return 2.0 * tp / (2.0 * tp + fp + fn)


def _official_metrics(
    pred: dict[str, Optional[str]],
    gold: dict[str, Optional[str]],
    step_data: dict[str, Any],
) -> dict[str, float]:
    """EVAL_METRICS §2 companions; case-sensitive, never fed to the advantage."""

    element_acc = _element_acc(pred["element_id"], gold.get("action"), step_data)
    op_f1 = _token_f1(
        _op_string(pred["action"], pred["value"]),
        _op_string(gold.get("action"), gold.get("value")),
    )
    return {
        "element_acc": element_acc,
        "op_f1": op_f1,
        "step_acc": 1.0 if element_acc == 1.0 and op_f1 == 1.0 else 0.0,
        "valid_positive": float(bool(step_data.get("valid_positive", False))),
    }


def _answer_score(
    pred: dict[str, Optional[str]],
    gold: dict[str, Optional[str]],
    step_data: dict[str, Any],
) -> dict[str, float]:
    """Semantic match vs gold.  Value rules live here only (not in format)."""

    gold_action = gold.get("action")
    gold_id = gold.get("element_id")
    gold_value = gold.get("value")

    action_hit = 1.0 if pred["action"] and gold_action and pred["action"] == gold_action else 0.0
    id_hit = _id_hit(pred["element_id"], gold_id, step_data)

    # Value: CLICK/NONE gold should have no Value line; SELECT/TYPE must match gold text.
    if gold_action in {"CLICK", "NONE"} or not gold_action:
        value_hit = 1.0 if not pred["value"] else 0.0
    else:
        value_hit = 1.0 if _normalize_value(pred["value"]) == _normalize_value(gold_value) else 0.0

    answer = W_ACTION * action_hit + W_ID * id_hit + W_VALUE * value_hit
    return {
        "action_hit": action_hit,
        "id_hit": id_hit,
        "value_hit": value_hit,
        "answer": answer,
    }


def _extract_gold(reward_input: dict[str, Any]) -> Optional[dict[str, Optional[str]]]:
    step_data = reward_input.get("step_data")
    if isinstance(step_data, dict):
        seq_target = step_data.get("seq_target")
        if seq_target is not None:
            return _gold_from_seq_target(str(seq_target))
    return None


def compute_score(reward_inputs: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Compute per-step reward: format (0..1) + answer (0..1) → overall."""

    outputs = []
    for reward_input in reward_inputs:
        response = str(reward_input.get("response", ""))
        pred = _parse_response(response)
        format_score = _format_score(pred, response)

        step_data = reward_input.get("step_data")
        step_data = step_data if isinstance(step_data, dict) else {}
        gold = _extract_gold(reward_input)
        if gold is None:
            outputs.append(
                {
                    "overall": W_FORMAT * format_score,
                    "format": format_score,
                    "answer": 0.0,
                    "action_hit": 0.0,
                    "id_hit": 0.0,
                    "value_hit": 0.0,
                    "element_acc": 0.0,
                    "op_f1": 0.0,
                    "step_acc": 0.0,
                    "valid_positive": 0.0,
                }
            )
            continue

        ans = _answer_score(pred, gold, step_data)
        official = _official_metrics(pred, gold, step_data)
        overall = W_FORMAT * format_score + W_ANSWER * ans["answer"]
        outputs.append(
            {
                "overall": overall,
                "format": format_score,
                "answer": ans["answer"],
                "action_hit": ans["action_hit"],
                "id_hit": ans["id_hit"],
                "value_hit": ans["value_hit"],
                **official,
            }
        )
    return outputs
