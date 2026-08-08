"""OmniACT PyAutoGUI reward.

Scores script structure, action sequence agreement, coordinate hits, key
presses, and typed text.  The scalar reward is for training; final leaderboard
numbers should still use OmniACT's official evaluator.
"""

from __future__ import annotations

import importlib.util
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

_DP_PATH = Path(__file__).resolve().parent / "dense_point.py"
_dp_spec = importlib.util.spec_from_file_location("dense_point_reward", _DP_PATH)
assert _dp_spec and _dp_spec.loader
_dp = importlib.util.module_from_spec(_dp_spec)
_dp_spec.loader.exec_module(_dp)
point_dense = _dp.point_dense

REWARD_NAME = "omniact_pyautogui_step"
REWARD_TYPE = "batch"

W_FORMAT = 0.3
W_ANSWER = 0.7
W_SEQ = 0.4
W_ACTION = 0.6
# REWARD_DENSE recomposition: overall only, answer frozen.
DENSE_W_ANSWER_POINT = 0.6   # point mode folds the seq weight back into answer
DENSE_W_ANSWER_FULL = 0.5
DENSE_W_SEQ = 0.1
DENSE_W_COORD = 0.1
_DENSE_MODES = ("off", "point", "full")
_CLICK_ACTIONS = {"click", "rightClick", "doubleClick", "moveTo", "dragTo"}
_PRESS_ACTIONS = {"press", "hotkey"}
_WRITE_ACTIONS = {"write", "typewrite"}

# module prefix case-insensitive: some gold task files use "Pyautogui.click(...)"
_PYAUTOGUI_LINE_RE = re.compile(r"(?i:pyautogui)\.([A-Za-z_]+)\s*\((.*)\)\s*$")
_COORD_RE = re.compile(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")
_STR_ARG_RE = re.compile(r"""['"](.*?)['"]""", re.DOTALL)

def _parse_script(script: str) -> list[dict[str, Any]]:
    """Parse pyautogui calls from arbitrary text (gold or prediction)."""

    calls: list[dict[str, Any]] = []
    for raw in (script or "").splitlines():
        line = raw.strip().strip("`")  # tolerate ```python fences leaking a backtick
        match = _PYAUTOGUI_LINE_RE.search(line)
        if not match:
            continue
        fn = match.group(1)
        args_raw = match.group(2).strip()
        x = y = None
        if fn in _CLICK_ACTIONS:
            coord = _COORD_RE.match(args_raw)
            if coord:
                x, y = float(coord.group(1)), float(coord.group(2))
        calls.append({"fn": fn, "args_raw": args_raw, "x": x, "y": y})
    return calls


def _string_args(args_raw: str) -> list[str]:
    return _STR_ARG_RE.findall(args_raw)


def _key_set(args_raw: str) -> frozenset[str]:
    """Keys for press/hotkey: set of quoted-string args (case/space-normalized)."""

    return frozenset(s.strip().lower() for s in _string_args(args_raw))


# ---------------------------------------------------------------------------
# eval.py-faithful penalties
# ---------------------------------------------------------------------------

def dynamic_dirichlet_l2_penalty(
    tl: tuple[float, float], br: tuple[float, float], px: float, py: float
) -> float:
    """Coordinate penalty = 1 - mu/(mu+dist); 0 when the click is inside the box.

    Faithful to OmniACT eval.py: ``dist`` is the L2 distance from (px,py) to the
    box EDGE (0 inside), ``mu`` is the box diagonal length.
    """

    len_x = br[0] - tl[0]
    len_y = br[1] - tl[1]
    box_cx = (tl[0] + br[0]) / 2.0
    box_cy = (tl[1] + br[1]) / 2.0
    dx = abs(box_cx - px) - (len_x * 0.5)
    dy = abs(box_cy - py) - (len_y * 0.5)
    dx = dx if dx > 0 else 0.0
    dy = dy if dy > 0 else 0.0
    dist = math.sqrt(dx * dx + dy * dy)
    mu = math.sqrt(len_x * len_x + len_y * len_y)
    if mu <= 0:
        # Degenerate box: only exact hit (dist==0) escapes penalty.
        return 0.0 if dist == 0 else 1.0
    score = mu / (dist + mu)
    return 1.0 - score


def _gold_box_for(boxes: dict[str, Any], cx: float, cy: float) -> Optional[tuple[tuple, tuple]]:
    """eval.py get_bounds: match a box whose CENTER equals the gold click point.

    Returns (top_left, bottom_right) or None if no center matches.
    """

    for meta in boxes.values():
        if not isinstance(meta, dict):
            continue
        tl = meta.get("top_left")
        br = meta.get("bottom_right")
        if not (isinstance(tl, (list, tuple)) and isinstance(br, (list, tuple))):
            continue
        mcx = (tl[0] + br[0]) / 2.0
        mcy = (tl[1] + br[1]) / 2.0
        # eval.py compares exact equality; allow a 1px tolerance for float parse.
        if abs(mcx - cx) <= 1.0 and abs(mcy - cy) <= 1.0:
            return (tuple(tl), tuple(br))
    return None


def _smoothed_bleu(reference: str, candidate: str) -> float:
    """Self-contained unigram+bigram BLEU (weights 0.5/0.5), add-1 smoothed.

    Matches eval.py's ``sentence_bleu(ref, cand, weights=(0.5,0.5))`` closely
    enough for reward shaping (stdlib only, no NLTK).
    """

    ref = (reference or "").split()
    cand = (candidate or "").split()
    if ref == cand:
        return 1.0  # exact match (incl. both empty) always scores full
    if not ref or not cand:
        return 0.0

    def ngram_precision(n: int) -> float:
        ref_ng = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
        cand_ng = Counter(tuple(cand[i : i + n]) for i in range(len(cand) - n + 1))
        total = sum(cand_ng.values())
        if total == 0:
            return 0.0
        overlap = sum(min(c, ref_ng.get(g, 0)) for g, c in cand_ng.items())
        # add-1 smoothing so a missing bigram does not zero the whole score.
        return (overlap + 1.0) / (total + 1.0)

    # degrade to unigram-only when either text is too short for bigrams.
    orders = (1, 2) if min(len(ref), len(cand)) >= 2 else (1,)
    precisions = [ngram_precision(n) for n in orders]
    if any(p <= 0 for p in precisions):
        return 0.0
    # geometric mean with equal weights over the available orders
    geo = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
    # brevity penalty
    if len(cand) >= len(ref):
        bp = 1.0
    else:
        bp = math.exp(1.0 - len(ref) / len(cand))
    return bp * geo


# ---------------------------------------------------------------------------
# Format (structural) score
# ---------------------------------------------------------------------------

def _format_score(response: str, pred_calls: list[dict[str, Any]]) -> float:
    """Continuous structural score in [0,1]: emitted valid pyautogui, low prose."""

    if not response or not response.strip():
        return 0.0
    lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
    if not lines:
        return 0.0
    pyautogui_lines = sum(1 for ln in lines if "pyautogui." in ln.lower())
    if pyautogui_lines == 0:
        return 0.0
    # ratio of pyautogui lines to total non-empty lines (penalize prose / markdown).
    ratio = pyautogui_lines / len(lines)
    # bonus for having parseable calls (well-formed parentheses/args).
    parse_bonus = 1.0 if pred_calls else 0.4
    return max(0.0, min(1.0, 0.5 * ratio + 0.5 * parse_bonus))


# ---------------------------------------------------------------------------
# OmniACT answer score (sequence + action), eval.py-faithful
# ---------------------------------------------------------------------------

def _score_answer(
    pred_calls: list[dict[str, Any]],
    gold_calls: list[dict[str, Any]],
    boxes: dict[str, Any],
) -> dict[str, float]:
    """Return {seq_match, action_score, click_pen, press_pen, write_pen, answer}."""

    n = len(gold_calls)
    if n == 0:
        return {
            "seq_match": 0.0, "action_score": 0.0,
            "click_pen": 0.0, "press_pen": 0.0, "write_pen": 0.0, "answer": 0.0,
        }

    # ---- sequence match flag (length + action types in order) ----
    seq_match = 1.0
    if len(pred_calls) != n:
        seq_match = 0.0
    else:
        for gold, pred in zip(gold_calls, pred_calls):
            if gold["fn"] != pred["fn"]:
                seq_match = 0.0
                break

    # ---- per-action penalties (only meaningful when seq_match == 1) ----
    click_pen = press_pen = write_pen = 0.0
    if seq_match == 1.0:
        per = 1.0 / n
        for gold, pred in zip(gold_calls, pred_calls):
            fn = gold["fn"]
            if fn in _CLICK_ACTIONS:
                if gold["x"] is None and pred["x"] is None:
                    continue  # argless on both sides (e.g. rightClick()) -> agreement
                if gold["x"] is None or pred["x"] is None:
                    click_pen += per  # one-sided missing coords -> full per-action penalty
                    continue
                box = _gold_box_for(boxes, gold["x"], gold["y"])
                if box is None:
                    # No bounding box for gold point: fall back to a normalized
                    # L2 between gold and pred click (penalty in [0,1)).
                    dist = math.hypot(gold["x"] - pred["x"], gold["y"] - pred["y"])
                    click_pen += per * (1.0 - 1.0 / (1.0 + dist / 100.0))
                else:
                    tl, br = box
                    click_pen += per * dynamic_dirichlet_l2_penalty(
                        tl, br, pred["x"], pred["y"]
                    )
            elif fn in _PRESS_ACTIONS:
                if _key_set(gold["args_raw"]) != _key_set(pred["args_raw"]):
                    press_pen += per
            elif fn in _WRITE_ACTIONS:
                gold_text = " ".join(_string_args(gold["args_raw"]))
                pred_text = " ".join(_string_args(pred["args_raw"]))
                write_pen += per * (1.0 - _smoothed_bleu(gold_text, pred_text))
            # scroll/hscroll: eval.py does not penalize arg value; type match suffices.

    action_score = max(seq_match - click_pen - press_pen - write_pen, 0.0)
    # Eval.py multiplies its per-sample scores by
    # ``sample_weight = len(gold_script) - 0.9`` ONLY when aggregating into
    # corpus totals that are later divided by ``ideal_score = sum(sample_weight)``
    # (i.e. it is a length-proportional CORPUS averaging weight, not part of the
    # per-sample score). We intentionally do NOT apply it here: this reward must
    # stay in the per-sample [0,1] range that GRPO uses for advantage
    # computation, and sample_weight (which can exceed 1) would break that range.
    answer = W_SEQ * seq_match + W_ACTION * action_score
    return {
        "seq_match": seq_match,
        "action_score": action_score,
        "click_pen": click_pen,
        "press_pen": press_pen,
        "write_pen": write_pen,
        "answer": answer,
    }


def _official_action_score(
    pred_calls: list[dict[str, Any]],
    gold_calls: list[dict[str, Any]],
    boxes: dict[str, Any],
    seq_match: float,
) -> float:
    """Official eval.py action score (companion metric, not for shaping).

    0.0 when the sequence does not match; otherwise max(1 - penalties, 0) with
    coordinate penalty ONLY for gold click/rightClick (moveTo/dragTo/doubleClick
    carry no argument penalty in the official matched branch).
    """

    n = len(gold_calls)
    if n == 0 or seq_match != 1.0:
        return 0.0
    per = 1.0 / n
    penalty = 0.0
    for gold, pred in zip(gold_calls, pred_calls):
        fn = gold["fn"]
        if fn in ("click", "rightClick"):
            if gold["x"] is None and pred["x"] is None:
                continue  # argless on both sides -> agreement
            if gold["x"] is None or pred["x"] is None:
                penalty += per
                continue
            box = _gold_box_for(boxes, gold["x"], gold["y"])
            if box is None:
                # No matched box: degenerate box at the gold point, penalty 0 only on exact hit.
                box = ((gold["x"], gold["y"]), (gold["x"], gold["y"]))
            tl, br = box
            penalty += per * dynamic_dirichlet_l2_penalty(tl, br, pred["x"], pred["y"])
        elif fn in _PRESS_ACTIONS:
            if _key_set(gold["args_raw"]) != _key_set(pred["args_raw"]):
                penalty += per
        elif fn in _WRITE_ACTIONS:
            gold_text = " ".join(_string_args(gold["args_raw"]))
            pred_text = " ".join(_string_args(pred["args_raw"]))
            penalty += per * (1.0 - _smoothed_bleu(gold_text, pred_text))
    return max(1.0 - penalty, 0.0)


# ---------------------------------------------------------------------------
# Dense diagnostics: computed OUTSIDE the seq_match gate
# ---------------------------------------------------------------------------

def _lcs_align(gold_fns: list[str], pred_fns: list[str]) -> dict[int, int]:
    """LCS backtrack over fn names -> {gold_idx: pred_idx} matched pairs.

    Pinned tie-break: when both suffixes yield the same LCS length, advance the
    GOLD index (skip the gold call), locked by a test.
    """

    n, m = len(gold_fns), len(pred_fns)
    lcs = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if gold_fns[i] == pred_fns[j]:
                lcs[i][j] = 1 + lcs[i + 1][j + 1]
            else:
                lcs[i][j] = max(lcs[i + 1][j], lcs[i][j + 1])
    align: dict[int, int] = {}
    i = j = 0
    while i < n and j < m:
        if gold_fns[i] == pred_fns[j]:
            align[i] = j
            i += 1
            j += 1
        elif lcs[i + 1][j] >= lcs[i][j + 1]:
            i += 1
        else:
            j += 1
    return align


def _seq_dense(pred_calls: list[dict[str, Any]], gold_calls: list[dict[str, Any]]) -> float:
    gold_fns = [c["fn"] for c in gold_calls]
    pred_fns = [c["fn"] for c in pred_calls]
    matched = len(_lcs_align(gold_fns, pred_fns))
    return matched / max(len(pred_fns), len(gold_fns), 1)


def _coord_dense(
    pred_calls: list[dict[str, Any]],
    gold_calls: list[dict[str, Any]],
    boxes: dict[str, Any],
    img_wh,
) -> float:
    """Mean point_dense over coordinate-carrying gold click-type calls, pred
    aligned by LCS; unmatched or coordinate-less pred contributes 0.0."""

    align = _lcs_align([c["fn"] for c in gold_calls], [c["fn"] for c in pred_calls])
    scores: list[float] = []
    for gi, gold in enumerate(gold_calls):
        if gold["fn"] not in _CLICK_ACTIONS or gold["x"] is None:
            continue
        box = _gold_box_for(boxes, gold["x"], gold["y"])
        if box is None:
            bbox = (gold["x"], gold["y"], gold["x"], gold["y"])  # degenerate box at the gold point
        else:
            tl, br = box
            bbox = (tl[0], tl[1], br[0], br[1])
        pred = pred_calls[align[gi]] if gi in align else None
        pred_xy = (pred["x"], pred["y"]) if pred is not None and pred["x"] is not None else None
        scores.append(point_dense(pred_xy, bbox, img_wh))
    return sum(scores) / len(scores) if scores else 0.0


def _img_wh(reward_input: dict[str, Any]):
    images = reward_input.get("images")
    size = getattr(images[0], "size", None) if images else None
    if isinstance(size, (tuple, list)) and len(size) == 2:
        return float(size[0]), float(size[1])
    return None


# ---------------------------------------------------------------------------
# Gold extraction
# ---------------------------------------------------------------------------

def _extract_gold(reward_input: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (gold_calls, boxes) from step_data, preferring the pre-parsed mirror."""

    step_data = reward_input.get("step_data")
    if not isinstance(step_data, dict):
        return [], {}

    operation = step_data.get("operation")
    if isinstance(operation, dict):
        calls = operation.get("calls")
        boxes = operation.get("boxes") or {}
        if isinstance(calls, list) and calls:
            return calls, boxes if isinstance(boxes, dict) else {}
        # fall back to re-parsing the stored script
        script = operation.get("script")
        if isinstance(script, str):
            return _parse_script(script), boxes if isinstance(boxes, dict) else {}

    # last resort: parse seq_target (which we set to the gold script verbatim)
    seq_target = step_data.get("seq_target")
    if isinstance(seq_target, str):
        return _parse_script(seq_target), {}
    return [], {}


# ---------------------------------------------------------------------------
# Public API (mirrors rewards/mind2web_trajectory.compute_score)
# ---------------------------------------------------------------------------

def compute_score(reward_inputs: list[dict[str, Any]], dense: str = "off") -> list[dict[str, float]]:
    """Compute per-step OmniACT reward: format (0..1) + answer (0..1) -> overall.

    ``dense`` only recomposes ``overall``; ``seq_dense``
    and ``coord_dense`` are always emitted and every other key is mode-invariant.
    """

    if dense is False:  # YAML parses bare `off` as boolean
        dense = "off"
    if dense not in _DENSE_MODES:
        raise ValueError(f"Unknown dense mode: {dense!r} (expected one of {_DENSE_MODES})")

    outputs: list[dict[str, float]] = []
    for reward_input in reward_inputs:
        response = str(reward_input.get("response", ""))
        pred_calls = _parse_script(response)
        format_score = _format_score(response, pred_calls)

        gold_calls, boxes = _extract_gold(reward_input)
        if not gold_calls:
            # No gold structure: dense keys are 0.0 (never vacuous 1.0), so
            # overall = W_FORMAT*format in every mode.
            outputs.append(
                {
                    "overall": W_FORMAT * format_score,
                    "format": format_score,
                    "answer": 0.0,
                    "seq_match": 0.0,
                    "action_score": 0.0,
                    "click_pen": 0.0,
                    "press_pen": 0.0,
                    "write_pen": 0.0,
                    "action_score_official": 0.0,
                    "gold_len": 0.0,
                    "seq_dense": 0.0,
                    "coord_dense": 0.0,
                }
            )
            continue

        ans = _score_answer(pred_calls, gold_calls, boxes)
        seq_dense = _seq_dense(pred_calls, gold_calls)
        coord_dense = _coord_dense(pred_calls, gold_calls, boxes, _img_wh(reward_input))
        if dense == "off":
            overall = W_FORMAT * format_score + W_ANSWER * ans["answer"]
        elif dense == "point":
            overall = (
                W_FORMAT * format_score
                + DENSE_W_ANSWER_POINT * ans["answer"]
                + DENSE_W_COORD * coord_dense
            )
        else:  # full
            overall = (
                W_FORMAT * format_score
                + DENSE_W_ANSWER_FULL * ans["answer"]
                + DENSE_W_SEQ * seq_dense
                + DENSE_W_COORD * coord_dense
            )
        outputs.append(
            {
                "overall": overall,
                "format": format_score,
                "answer": ans["answer"],
                "seq_match": ans["seq_match"],
                "action_score": ans["action_score"],
                "click_pen": ans["click_pen"],
                "press_pen": ans["press_pen"],
                "write_pen": ans["write_pen"],
                "action_score_official": _official_action_score(
                    pred_calls, gold_calls, boxes, ans["seq_match"]
                ),
                "gold_len": float(len(gold_calls)),
                "seq_dense": seq_dense,
                "coord_dense": coord_dense,
            }
        )
    return outputs
