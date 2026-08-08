"""Per-state observation-budget helpers for the challenger curriculum."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Optional

BUDGET_LEVELS: dict[str, list[int]] = {
    "mind2web": [1, 2, 4, 8, 16],
    "android_control": [1, 2, 4, 8],
    "omniact": [1, 2, 4, 8, 16],
    "screenspot_pro": [1, 2, 4, 8, 16],
}


def levels_for(benchmark: str) -> list[int]:
    return list(BUDGET_LEVELS[benchmark])


def b_max_for(benchmark: str) -> int:
    return max(BUDGET_LEVELS[benchmark])


def clamp_level(benchmark: str, b: int) -> int:
    """Largest level of `benchmark` that is <= b, else the smallest level."""

    levels = BUDGET_LEVELS[benchmark]
    fits = [level for level in levels if level <= int(b)]
    return max(fits) if fits else min(levels)


def make_state_uid(benchmark: str, annotation_id: str, step_index: int) -> str:
    return f"{benchmark}/{annotation_id}:{int(step_index)}"


def pool_slice(items: list, offset: int, max_examples: Optional[int], drop_mode: bool) -> list:
    """Slice the task pool for one curriculum round.

    ``offset`` rotates the pool across rounds so a round never re-mines the tasks
    the previous round already mastered. In drop mode the budget file has already
    selected the tasks, so the offset must NOT apply (it would slice past the
    filtered list and yield an empty dataset).
    """

    if drop_mode:
        return items[: int(max_examples)] if max_examples is not None else items
    start = max(0, int(offset or 0))
    if max_examples is None:
        return items[start:]
    return items[start : start + int(max_examples)]


def load_budgets(path: Optional[str]) -> dict[str, int]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {str(uid): int(b) for uid, b in raw.items()}


def load_phat(path: Optional[str]) -> dict[str, dict[str, float]]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_budget(
    budgets: dict[str, int], uid: str, budget_level: Optional[int], benchmark: str
) -> Optional[int]:
    """Per-state budget wins over the uniform level; None = uncompressed."""

    b = budgets.get(uid, budget_level)
    if b is None:
        return None
    return clamp_level(benchmark, int(b))


# --- gold-pin validity ------------------------------------------------------


def omniact_gold_elem_ids(gold_calls: list[dict], boxes: dict[str, Any]) -> list[str]:
    """Distinct element ids whose box center matches a gold call within 1px per axis.

    Same matching rule as rewards/omniact.py::_gold_box_for; gold calls without
    coordinates (or without any matching box) do not contribute an id.
    """

    points = [
        (call.get("x"), call.get("y"))
        for call in gold_calls
        if call.get("x") is not None and call.get("y") is not None
    ]
    gold_ids: list[str] = []
    for elem_id, meta in boxes.items():
        if not isinstance(meta, dict):
            continue
        tl = meta.get("top_left")
        br = meta.get("bottom_right")
        if not (isinstance(tl, (list, tuple)) and isinstance(br, (list, tuple))):
            continue
        mcx = (tl[0] + br[0]) / 2.0
        mcy = (tl[1] + br[1]) / 2.0
        for x, y in points:
            if abs(mcx - x) <= 1.0 and abs(mcy - y) <= 1.0:
                if elem_id not in gold_ids:
                    gold_ids.append(elem_id)
                break
    return gold_ids


def valid_by_level(benchmark: str, step_payload: dict[str, Any]) -> dict[str, bool]:
    """Gold-pin validity of every budget level for one emitted step payload.

    mind2web / android_control compression can never hide the gold target;
    omniact needs all gold boxes to fit the element budget; screenspot_pro
    needs the gold bbox to keep >= 2px on its short side after downscaling.
    """

    levels = levels_for(benchmark)
    if benchmark == "omniact":
        operation = step_payload["operation"]
        n_gold = len(omniact_gold_elem_ids(operation.get("calls") or [], operation.get("boxes") or {}))
        return {str(b): n_gold <= b for b in levels}
    if benchmark == "screenspot_pro":
        operation = step_payload["operation"]
        bbox = operation["bbox"]
        short_side = min(bbox[2] - bbox[0], bbox[3] - bbox[1])
        b_max = max(levels)
        return {
            str(b): short_side * screenspot_scale(b, b_max, operation.get("img_size")) >= 2.0
            for b in levels
        }
    return {str(b): True for b in levels}


# --- screenspot image budget --------------------------------------------------

# Processor pixel window; MUST mirror data.min_pixels/max_pixels in the
# screenspot_pro / unified / challenger yamls (process_image re-clamps every
# image into this window after the file-level budget downscale).
SCREENSPOT_MIN_PIXELS = 262144
SCREENSPOT_MAX_PIXELS = 1048576


def screenspot_scale(b: int, b_max: int, img_size: Any = None) -> float:
    """File-level downscale factor for budget ``b``.

    With ``img_size`` (``[width, height]`` of the source file) the scale targets
    ``(b / b_max) *`` the EFFECTIVE baseline the processor renders (raw pixels
    clamped to SCREENSPOT_MAX_PIXELS), not the raw file: process_image re-clamps
    into [min_pixels, max_pixels], so the naive ``sqrt(b / b_max)`` collapses
    adjacent levels onto the same post-clamp size for large screens (a 2560x1440
    file lands on max_pixels at both b=16 and b=8). Without ``img_size`` it falls
    back to the nominal ``sqrt(b / b_max)``.
    """

    nominal = math.sqrt(b / b_max)
    if not (isinstance(img_size, (list, tuple)) and len(img_size) >= 2):
        return nominal
    raw = float(img_size[0]) * float(img_size[1])
    if raw <= 0:
        return nominal
    target = (b / b_max) * min(raw, float(SCREENSPOT_MAX_PIXELS))
    return min(1.0, math.sqrt(target / raw))


def scaled_image(image_path: str, scale: float, cache_dir: str) -> str:
    """Downscale an image by `scale`, cached on disk (atomic against worker races)."""

    # Key on a digest of the FULL source path, not just the stem: ScreenSpot-Pro
    # basenames collide across app subdirs (blender_windows/... vs excel_mac/...).
    digest = hashlib.md5(str(image_path).encode("utf-8")).hexdigest()[:8]
    cached_path = (
        Path(cache_dir) / f"{Path(image_path).stem}_{digest}_s{int(round(scale * 1000)):04d}.png"
    )
    if cached_path.exists():
        return str(cached_path)

    from PIL import Image

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as image:
        width, height = image.size
        resized = image.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.LANCZOS,
        )
    tmp_path = Path(cache_dir) / f".{cached_path.name}.{os.getpid()}.tmp"
    resized.save(tmp_path, format="PNG")
    os.replace(tmp_path, cached_path)
    return str(cached_path)
