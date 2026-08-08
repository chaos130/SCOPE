"""Cost-success frontier from per-budget frontier evals.

Reads the official_metrics.json each frontier eval wrote under
logs/val_dumps/<bench>_<tag>_frontier_b<b>/, pairs the primary success metric with
the measured cost (mean prompt tokens), and emits the frontier table plus two
scalars: compression ratio (least cost holding >=95% of full-budget success) and
AUC (mean success across the normalized-cost range). Stdlib only.

Usage:
    python experiments/frontier.py --bench mind2web [--tag ours] [--retain 0.95]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

# Primary success metric per benchmark (the frontier y-axis).
_SUCCESS_KEY = {
    "mind2web": "step_acc",
    "android_control": "step_acc",
    "omniact": "sequence_score",
    "screenspot_pro": "click_acc",
}
_REPO = Path(__file__).resolve().parent.parent


def _load_points(bench: str, tag: str) -> list[dict[str, Any]]:
    key = _SUCCESS_KEY[bench]
    dumps = _REPO / "logs" / "val_dumps"
    points = []
    for jp in sorted(dumps.glob(f"{bench}_{tag}_frontier_b*/official_metrics.json")):
        b = int(jp.parent.name.rsplit("_b", 1)[1])
        m = json.loads(jp.read_text(encoding="utf-8")).get("metrics", {})
        success, cost = m.get(key), m.get("cost_tokens")
        if success is None or cost is None:
            continue
        points.append({"b": b, "success": float(success), "cost_tokens": float(cost)})
    points.sort(key=lambda p: p["b"])
    return points


def _auc(xs: list[float], ys: list[float]) -> Optional[float]:
    # Mean success over the normalized-cost span (trapezoidal / span).
    if len(xs) < 2 or xs[-1] == xs[0]:
        return None
    area = sum((xs[i + 1] - xs[i]) * (ys[i + 1] + ys[i]) / 2.0 for i in range(len(xs) - 1))
    return area / (xs[-1] - xs[0])


def build(bench: str, tag: str, retain: float) -> dict[str, Any]:
    points = _load_points(bench, tag)
    if not points:
        raise FileNotFoundError(f"no frontier evals under logs/val_dumps/{bench}_{tag}_frontier_b*")
    cost_full = max(p["cost_tokens"] for p in points)  # b_max = full budget
    success_full = next(p["success"] for p in reversed(points))  # largest b
    for p in points:
        p["cost_norm"] = p["cost_tokens"] / cost_full if cost_full else None

    # compression: least normalized cost whose success >= retain * full-budget success
    target = retain * success_full
    reachable = [p for p in points if success_full > 0 and p["success"] >= target]
    compression = min((p["cost_norm"] for p in reachable), default=None)

    xs = [p["cost_norm"] for p in points]
    ys = [p["success"] for p in points]
    return {
        "benchmark": bench, "tag": tag, "success_key": _SUCCESS_KEY[bench],
        "success_full": success_full, "cost_full_tokens": cost_full,
        "retain": retain, "compression_ratio": compression, "auc": _auc(xs, ys),
        "points": points,
    }


def render_markdown(r: dict[str, Any]) -> str:
    lines = [
        f"# Cost-success frontier — {r['benchmark']} ({r['tag']})",
        "",
        f"Success = `{r['success_key']}`; cost = mean prompt tokens. "
        f"Full budget: {r['success_full']:.4f} @ {r['cost_full_tokens']:.0f} tokens.",
        "",
        "| budget b | success | cost (tokens) | cost (norm) |",
        "|---|---|---|---|",
    ]
    for p in r["points"]:
        lines.append(f"| {p['b']} | {p['success']:.4f} | {p['cost_tokens']:.0f} | {p['cost_norm']:.3f} |")
    cr = "-" if r["compression_ratio"] is None else f"{r['compression_ratio']:.3f}"
    auc = "-" if r["auc"] is None else f"{r['auc']:.4f}"
    lines += [
        "",
        f"- **compression ratio** (cost holding >={r['retain']:.0%} of full success): **{cr}**",
        f"- **AUC** (mean success across the cost range): **{auc}**",
    ]
    return "\n".join(lines) + "\n"


def render_tsv(r: dict[str, Any]) -> str:
    lines = ["b\tsuccess\tcost_tokens\tcost_norm"]
    for p in r["points"]:
        lines.append(f"{p['b']}\t{p['success']:.4f}\t{p['cost_tokens']:.0f}\t{p['cost_norm']:.3f}")
    lines.append(f"compression_ratio\t{r['compression_ratio']}")
    lines.append(f"auc\t{r['auc']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench", required=True, choices=list(_SUCCESS_KEY))
    parser.add_argument("--tag", default="ours", help="experiment tag (ours|ours2|ours3|...)")
    parser.add_argument("--retain", type=float, default=0.95, help="success-retention target for compression ratio")
    parser.add_argument("--results_dir", default=str(_REPO / "results"))
    args = parser.parse_args()

    try:
        r = build(args.bench, args.tag, args.retain)
    except (FileNotFoundError, ValueError) as error:
        print(f"[frontier] ERROR: {error}", file=sys.stderr)
        sys.exit(2)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"frontier_{args.bench}_{args.tag}"
    (results_dir / f"{stem}.md").write_text(render_markdown(r), encoding="utf-8")
    (results_dir / f"{stem}.tsv").write_text(render_tsv(r), encoding="utf-8")
    print(render_markdown(r))
    print(f"[frontier] wrote {results_dir / f'{stem}.md'}")


if __name__ == "__main__":
    main()
