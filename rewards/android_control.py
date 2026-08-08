"""AndroidControl reward.

Grounded steps reuse the Mind2Web Element/Action/Value scorer.  Gesture and
non-grounded steps use AndroidControl metadata from ``step_data``.  Every row
also emits the official ``step_acc`` companion.
"""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path
from typing import Any, Optional

_M2W_PATH = Path(__file__).resolve().parent / "mind2web_trajectory.py"
_spec = importlib.util.spec_from_file_location("mind2web_trajectory_reward", _M2W_PATH)
assert _spec and _spec.loader
_m2w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m2w)

_parse_response = _m2w._parse_response          # Element/Action/Value parser
_format_score = _m2w._format_score              # continuous format head [0,1]
_answer_score = _m2w._answer_score              # grounded action/id/value head
_gold_from_seq_target = _m2w._gold_from_seq_target
W_FORMAT = _m2w.W_FORMAT
W_ANSWER = _m2w.W_ANSWER

_DP_PATH = Path(__file__).resolve().parent / "dense_point.py"
_dp_spec = importlib.util.spec_from_file_location("dense_point_reward", _DP_PATH)
assert _dp_spec and _dp_spec.loader
_dp = importlib.util.module_from_spec(_dp_spec)
_dp_spec.loader.exec_module(_dp)
point_dense = _dp.point_dense

# REWARD_DENSE recomposition: overall only, answer frozen.
DENSE_W_FORMAT = 0.5
DENSE_W_ANSWER = 0.4
DENSE_W_POINT = 0.1
_DENSE_MODES = ("off", "point", "full")

# The AC system prompt sanctions gesture verbs that the Mind2Web format head
# would score as invalid; widen the whitelist on this module's private copy.
_m2w._VALID_ACTIONS = _m2w._VALID_ACTIONS | {
    "LONG_PRESS", "LONG_CLICK", "TAP", "INPUT_TEXT", "OPEN_APP", "SCROLL",
    "SWIPE", "NAVIGATE_HOME", "NAVIGATE_BACK", "HOME", "BACK", "WAIT", "STATUS",
}

REWARD_NAME = "android_control_step"
REWARD_TYPE = _m2w.REWARD_TYPE  # "batch"

# Shaping and official step_acc share this one tolerance definition.
AC_CLICK_TOL_FRAC = float(os.environ.get("AC_CLICK_TOL_FRAC", "0.14"))
_CLICK_TOL_FRAC = AC_CLICK_TOL_FRAC
_DIRECTION_RE = re.compile(r"\b(up|down|left|right)\b", re.IGNORECASE)
_COORD_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")

# Official verb-equivalence classes, keyed by the gold
# action_type after adapter normalization. No cross-class pooling: a wrong
# verb never earns type or parameter credit.
_AT_CANON = {"input_text": "type", "long_click": "long_press", "tap": "click"}
_VERB_EQUIV = {
    "click": {"CLICK", "TAP"},
    "long_press": {"LONG_PRESS", "LONG_CLICK"},
    "type": {"TYPE", "INPUT_TEXT"},
    "scroll": {"SCROLL", "SWIPE"},  # SWIPE only with the inverted direction
    "navigate_home": {"NAVIGATE_HOME", "HOME"},
    "navigate_back": {"NAVIGATE_BACK", "BACK"},
    "open_app": {"OPEN_APP"},
    "wait": {"WAIT"},
    "status": {"STATUS"},
}
_INVERT_DIR = {"up": "down", "down": "up", "left": "right", "right": "left"}


def _norm(s: Any) -> str:
    return str(s or "").strip().lower()


def _canon_action_type(gold_action: dict[str, Any]) -> str:
    at = _norm(gold_action.get("action_type"))
    return _AT_CANON.get(at, at)


def _verb_matches(action_type: str, verb: Optional[str]) -> bool:
    return bool(verb) and str(verb).upper() in _VERB_EQUIV.get(action_type, set())


def _coord_match(pred_xy: tuple[float, float], gold_xy: tuple[float, float], screen_wh) -> bool:
    """Fallback point rule: Euclidean distance <= 0.14 x screen diagonal."""
    w, h = (screen_wh or (1080, 2400))
    diag = (float(w) ** 2 + float(h) ** 2) ** 0.5
    dx = float(pred_xy[0]) - float(gold_xy[0])
    dy = float(pred_xy[1]) - float(gold_xy[1])
    return (dx * dx + dy * dy) ** 0.5 <= _CLICK_TOL_FRAC * diag


def _point_correct(point, gold_action: dict[str, Any], gold_target, screen_wh) -> float:
    """Official point rule: containment in the gold element bbox when one
    exists, else the diagonal-distance fallback against the gold (x, y)."""
    if point is None:
        return 0.0
    bbox = (gold_target or {}).get("bbox") or (gold_target or {}).get("bounds")
    if bbox is not None and len(bbox) == 4:
        left, top, right, bottom = (float(v) for v in bbox)
        return 1.0 if left <= float(point[0]) <= right and top <= float(point[1]) <= bottom else 0.0
    gx, gy = gold_action.get("x"), gold_action.get("y")
    if gx is None or gy is None:
        return 0.0
    return 1.0 if _coord_match(point, (gx, gy), screen_wh) else 0.0


def _pred_point(pred: dict[str, Any], sd: dict[str, Any]):
    """Predicted tap point: grounded `id=N` -> candidate bbox center; else the
    `Value: x,y` coordinates; None when neither resolves (missing-tree fallback)."""
    eid = pred.get("element_id")
    if eid is not None and str(eid).isdigit():
        bboxes = sd.get("ac_candidate_bboxes") or []
        idx = int(eid)
        if 0 <= idx < len(bboxes) and bboxes[idx]:
            left, top, right, bottom = bboxes[idx]
            return ((float(left) + float(right)) / 2.0, (float(top) + float(bottom)) / 2.0)
    coord = _COORD_RE.search(str(pred.get("value") or ""))
    if coord:
        return (float(coord.group(1)), float(coord.group(2)))
    return None


def _pred_direction(pred: dict[str, Any], response: str) -> Optional[str]:
    m = _DIRECTION_RE.search(str(pred.get("value") or "")) or _DIRECTION_RE.search(response or "")
    return m.group(1).lower() if m else None


def _direction_hit(verb: Optional[str], pred_dir: Optional[str], gold_dir: str) -> float:
    """SCROLL must match the gold direction verbatim; SWIPE matches the
    inverted direction (swipe up == scroll down)."""
    want = _INVERT_DIR.get(gold_dir) if str(verb or "").upper() == "SWIPE" else gold_dir
    return 1.0 if (pred_dir or "") == (want or "") else 0.0


def _official_step_acc(pred: dict[str, Any], response: str, sd: dict[str, Any]) -> float:
    """Official relaxed binary match against step_data['ac_action'] (§3)."""
    gold = sd.get("ac_action") or {}
    at = _canon_action_type(gold)
    verb = pred.get("action")
    if not _verb_matches(at, verb):
        return 0.0
    if at in {"click", "long_press"}:
        point = _pred_point(pred, sd)
        return _point_correct(point, gold, sd.get("ac_target_element"), sd.get("ac_screen_wh"))
    if at == "type":
        # Typed text: exact, whitespace-stripped, case-sensitive; no coordinate requirement.
        return 1.0 if (pred.get("value") or "").strip() == str(gold.get("text") or "").strip() else 0.0
    if at == "scroll":
        return _direction_hit(verb, _pred_direction(pred, response), _norm(gold.get("direction")))
    if at == "open_app":
        return 1.0 if _norm(pred.get("value")) == _norm(gold.get("app_name")) else 0.0
    if at == "status":
        return 1.0 if _norm(pred.get("value")) == _norm(gold.get("goal_status")) else 0.0
    return 1.0  # navigate_home / navigate_back / wait: verb match suffices


def _parse_freeform_action(response: str) -> dict[str, Any]:
    """Parse a NON-grounded action (verb, Value text, direction, coords)."""
    parsed = _parse_response(response)
    out: dict[str, Any] = {"verb": parsed.get("action"), "value": parsed.get("value")}
    out["direction"] = _pred_direction(parsed, response)
    if parsed.get("value"):
        coord = _COORD_RE.search(str(parsed["value"]))
        if coord:
            out["xy"] = (float(coord.group(1)), float(coord.group(2)))
    return out


def _gesture_param_hit(at: str, verb: Optional[str], pred: dict[str, Any],
                       gold_action: dict[str, Any], gold_target, screen_wh) -> float:
    if at in {"navigate_home", "navigate_back", "wait"}:
        return 1.0  # no parameter; correctness == verb match
    if at == "status":
        return 1.0 if _norm(pred.get("value")) == _norm(gold_action.get("goal_status")) else 0.0
    if at == "scroll":
        return _direction_hit(verb, _norm(pred.get("direction")) or None, _norm(gold_action.get("direction")))
    if at == "open_app":
        return 1.0 if _norm(pred.get("value")) == _norm(gold_action.get("app_name")) else 0.0
    if at == "type":
        # Typed text only, no coordinate requirement.
        return 1.0 if _norm(pred.get("value")) == _norm(gold_action.get("text")) else 0.0
    if at in {"click", "long_press"}:
        return _point_correct(pred.get("xy"), gold_action, gold_target, screen_wh)
    return 0.0


def _nongrounded_answer(pred: dict[str, Any], gold_action: dict[str, Any], gold_target, screen_wh) -> dict[str, float]:
    """Score a gesture / non-grounded gold action against the policy response.

    Components (weights sum to 1.0):
      * 0.6  action verb correct (official equivalence classes, no pooling)
      * 0.4  parameter correct (direction / app_name / text / point), gated on
             the verb: a wrong verb never earns parameter credit.
    Returns the same keys the generic answer head returns so downstream metric
    reduction is uniform.
    """
    at = _canon_action_type(gold_action)
    verb = pred.get("verb")
    type_hit = 1.0 if _verb_matches(at, verb) else 0.0
    param_hit = _gesture_param_hit(at, verb, pred, gold_action, gold_target, screen_wh) if type_hit else 0.0

    answer = 0.6 * type_hit + 0.4 * param_hit
    return {
        "action_hit": type_hit,
        "id_hit": 0.0,          # no element id for gesture actions
        "value_hit": param_hit,  # reuse the slot for "parameter correct"
        "answer": answer,
    }


def _step_data(reward_input: dict[str, Any]) -> dict[str, Any]:
    sd = reward_input.get("step_data")
    return sd if isinstance(sd, dict) else {}


def _img_wh(reward_input: dict[str, Any], sd: dict[str, Any]) -> tuple[float, float]:
    """§9 resolution order: images[0].size -> ac_screen_wh -> (1080, 2400)."""
    images = reward_input.get("images")
    size = getattr(images[0], "size", None) if images else None
    if isinstance(size, (tuple, list)) and len(size) == 2:
        return float(size[0]), float(size[1])
    wh = sd.get("ac_screen_wh")
    if isinstance(wh, (tuple, list)) and len(wh) == 2:
        return float(wh[0]), float(wh[1])
    return 1080.0, 2400.0


def _dense_point(pred: dict[str, Any], sd: dict[str, Any], reward_input: dict[str, Any]) -> float:
    """point_dense diagnostic: click/long_press gold only, else 0.0."""
    gold = sd.get("ac_action") or {}
    if _canon_action_type(gold) not in ("click", "long_press"):
        return 0.0
    target = sd.get("ac_target_element") or {}
    bbox = target.get("bbox") or target.get("bounds")
    if not (bbox is not None and len(bbox) == 4):
        gx, gy = gold.get("x"), gold.get("y")
        if gx is None or gy is None:
            return 0.0
        bbox = (float(gx), float(gy), float(gx), float(gy))  # degenerate box
    return point_dense(_pred_point(pred, sd), bbox, _img_wh(reward_input, sd))


def compute_score(reward_inputs: list[dict[str, Any]], dense: str = "off") -> list[dict[str, float]]:
    """Per-step reward: format (generic) + answer (grounded OR gesture variant).

    Routing:
      * grounded step (ac_is_grounded True, real Element/Action/Value gold)
        -> delegate the ANSWER head to the generic Mind2Web reward verbatim.
      * non-grounded step -> use the gesture/coordinate head here.
    The FORMAT head is always the generic one (the output schema is shared).
    Overall = W_FORMAT*format + W_ANSWER*answer (same weights as generic).
    ``step_acc`` is the official companion, computed uniformly for every row.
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
        pred = _parse_response(response)
        format_score = _format_score(pred, response)

        sd = _step_data(reward_input)
        seq_target = sd.get("seq_target")
        # Normalize like _gold_from_seq_target (strip + lowercase, treat blank/
        # "none" as NON-grounded) so the routing fallback is robust.
        seq_norm = str(seq_target).strip().lower() if seq_target is not None else ""
        seq_is_real = seq_norm not in ("", "none")
        is_grounded = bool(sd.get("ac_is_grounded", seq_is_real))

        if is_grounded and seq_is_real:
            # Identical to the generic reward's answer path.
            gold = _gold_from_seq_target(str(seq_target))
            ans = _answer_score(pred, gold, sd)
        else:
            gold_action = sd.get("ac_action") or {}
            gold_target = sd.get("ac_target_element")
            screen_wh = sd.get("ac_screen_wh")
            freeform = _parse_freeform_action(response)
            ans = _nongrounded_answer(freeform, gold_action, gold_target, screen_wh)

        pd = _dense_point(pred, sd, reward_input)
        if dense == "off":
            overall = W_FORMAT * format_score + W_ANSWER * ans["answer"]
        else:  # point/full are identical here: no sequence structure
            overall = DENSE_W_FORMAT * format_score + DENSE_W_ANSWER * ans["answer"] + DENSE_W_POINT * pd
        outputs.append(
            {
                "overall": overall,
                "format": format_score,
                "answer": ans["answer"],
                "action_hit": ans["action_hit"],
                "id_hit": ans["id_hit"],
                "value_hit": ans["value_hit"],
                "step_acc": _official_step_acc(pred, response, sd),
                "point_dense": pd,
            }
        )
    return outputs
