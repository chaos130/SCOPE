"""Dense point-grounding reward.

``point_dense`` blends a size-adaptive Gaussian near field (GUI-G^2) with a
quadratic far field normalized by the image extent (SE-GUI), so a miss still
carries a distance gradient instead of collapsing to 0. Math only, no I/O.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

_EPS = 1e-6


def point_dense(
    pred_xy: Optional[Sequence[float]],
    bbox: Optional[Sequence[float]],
    img_wh: Optional[Sequence[float]],
    alpha: float = 0.5,
    w_g: float = 0.5,
    w_f: float = 0.5,
) -> float:
    """Return ``w_g*R_gauss + w_f*R_far`` in [0,1]; 0.0 when pred or bbox is absent.

    R_gauss = exp(-0.5*[((px-cx)/sx)^2 + ((py-cy)/sy)^2]), s = max(alpha*side, eps).
    R_far   = max(0, 1 - d/d_max)^2, d_max = bbox-center -> farthest image corner;
    the R_far term is 0.0 when ``img_wh`` is unresolvable.
    """

    if pred_xy is None or bbox is None or len(bbox) != 4:
        return 0.0
    px, py = float(pred_xy[0]), float(pred_xy[1])
    x1, y1, x2, y2 = (float(v) for v in bbox)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    sx = max(alpha * (x2 - x1), _EPS)
    sy = max(alpha * (y2 - y1), _EPS)
    zx, zy = (px - cx) / sx, (py - cy) / sy
    try:
        r_gauss = math.exp(-0.5 * (zx * zx + zy * zy))
    except OverflowError:
        r_gauss = 0.0

    r_far = 0.0
    if img_wh is not None and len(img_wh) == 2:
        w, h = float(img_wh[0]), float(img_wh[1])
        d = math.hypot(px - cx, py - cy)
        d_max = max(math.hypot(max(cx, w - cx), max(cy, h - cy)), _EPS)
        r_far = max(0.0, 1.0 - d / d_max) ** 2

    return min(max(w_g * r_gauss + w_f * r_far, 0.0), 1.0)
