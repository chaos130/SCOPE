"""Offline official-metrics aggregator.

Reads a VAL_DUMP_DIR of step_*.json trajectory dumps from a single-benchmark
val run (n=1) and reduces the companion reward keys to the official tables.
Never rescores responses. Stdlib only.

Usage:
    python experiments/official_metrics.py --dump_dir logs/val_dumps/<exp> [--benchmark <name>]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Optional

BENCHMARKS = ("mind2web", "android_control", "omniact", "screenspot_pro")

# Companion-key signature -> benchmark, checked in this order.
_SIGNATURE = (
    ("element_acc", "mind2web"),
    ("action_score_official", "omniact"),
    ("click_acc", "screenspot_pro"),
    ("step_acc", "android_control"),
)

# Fraction metrics that get a convenience *_pct companion in the report.
_PCT_KEYS = {
    "element_acc", "op_f1", "step_acc", "task_sr", "episode_acc",
    "sequence_score", "action_score", "click_acc", "click_acc_text", "click_acc_icon",
}


def _classify_row(reward: dict[str, Any]) -> Optional[str]:
    for key, bench in _SIGNATURE:
        if key in reward:
            return bench
    return None


def load_rows(dump_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """Flatten tasks -> first trajectory -> steps across all step_*.json files.

    Returns (rows, n_multi_traj_tasks). Each row: task_uid, trajectory_id,
    step_index, reward dict, extras dict. Dedup on (task_uid, trajectory_id,
    step_index), first occurrence wins (AGG-1).
    """
    files = sorted(dump_dir.glob("step_*.json"))
    if not files:
        raise FileNotFoundError(f"no step_*.json files in {dump_dir}")

    rows: list[dict[str, Any]] = []
    chosen_traj: dict[str, str] = {}
    multi_traj_tasks: set[str] = set()
    seen: set[tuple[str, str, int]] = set()
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for task in payload.get("tasks", []):
            task_uid = str(task.get("task_uid"))
            for trajectory in task.get("trajectories", []):
                traj_id = str(trajectory.get("trajectory_id"))
                if task_uid not in chosen_traj:
                    chosen_traj[task_uid] = traj_id
                elif chosen_traj[task_uid] != traj_id:
                    multi_traj_tasks.add(task_uid)
                    continue
                for step in trajectory.get("steps", []):
                    step_index = int(step.get("step_index", 0))
                    key = (task_uid, traj_id, step_index)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append(
                        {
                            "task_uid": task_uid,
                            "trajectory_id": traj_id,
                            "step_index": step_index,
                            "reward": step.get("reward") or {},
                            "extras": step.get("extras") or {},
                            "prompt_token_length": step.get("prompt_token_length"),
                        }
                    )
    return rows, len(multi_traj_tasks)


def detect_benchmark(rows: list[dict[str, Any]], override: Optional[str] = None) -> str:
    benches = {_classify_row(row["reward"]) for row in rows}
    benches.discard(None)
    if len(benches) > 1:
        raise ValueError(f"mixed-benchmark dump dir (signatures: {sorted(benches)}); use one dump per benchmark")
    if override is not None:
        return override
    if not benches:
        raise ValueError("no companion reward keys found in dump; pass --benchmark or re-run the val dump")
    return benches.pop()


def _mean(values: list[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _cost_tokens(rows: list[dict[str, Any]]) -> Optional[float]:
    """Mean prompt token length — the measured cost for the cost-success frontier."""
    return _mean([float(r["prompt_token_length"]) for r in rows if r.get("prompt_token_length") is not None])


def reduce_mind2web(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if float(r["reward"].get("valid_positive", 0.0)) == 1.0]
    by_task: dict[str, list[float]] = defaultdict(list)
    for row in valid:
        by_task[row["task_uid"]].append(float(row["reward"].get("step_acc", 0.0)))
    n_tasks_valid = len(by_task)
    task_sr = _mean([1.0 if all(a == 1.0 for a in accs) else 0.0 for accs in by_task.values()])
    return OrderedDict(
        element_acc=_mean([float(r["reward"].get("element_acc", 0.0)) for r in valid]),
        op_f1=_mean([float(r["reward"].get("op_f1", 0.0)) for r in valid]),
        step_acc=_mean([float(r["reward"].get("step_acc", 0.0)) for r in valid]),
        task_sr=task_sr,
        cost_tokens=_cost_tokens(rows),
        n_steps_total=len(rows),
        n_steps_valid=len(valid),
        n_tasks=len({r["task_uid"] for r in rows}),
        n_tasks_valid=n_tasks_valid,
    )


def reduce_android_control(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_episode: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_episode[row["task_uid"]].append(float(row["reward"].get("step_acc", 0.0)))
    episode_acc = _mean([1.0 if all(a == 1.0 for a in accs) else 0.0 for accs in by_episode.values()])
    return OrderedDict(
        step_acc=_mean([float(r["reward"].get("step_acc", 0.0)) for r in rows]),
        episode_acc=episode_acc,
        cost_tokens=_cost_tokens(rows),
        n_steps=len(rows),
        n_episodes=len(by_episode),
    )


def reduce_omniact(rows: list[dict[str, Any]]) -> dict[str, Any]:
    weighted = [r for r in rows if float(r["reward"].get("gold_len", 0.0)) > 0.0]
    total_w = sum(float(r["reward"]["gold_len"]) - 0.9 for r in weighted)
    seq = act = None
    if total_w > 0.0:
        seq = sum((float(r["reward"]["gold_len"]) - 0.9) * float(r["reward"].get("seq_match", 0.0)) for r in weighted) / total_w
        act = sum((float(r["reward"]["gold_len"]) - 0.9) * float(r["reward"].get("action_score_official", 0.0)) for r in weighted) / total_w
    return OrderedDict(
        sequence_score=seq,
        action_score=act,
        cost_tokens=_cost_tokens(rows),
        n_samples=len(weighted),
        n_skipped_no_gold=len(rows) - len(weighted),
    )


def reduce_screenspot_pro(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def acc(subset: list[dict[str, Any]]) -> Optional[float]:
        return _mean([float(r["reward"].get("click_acc", 0.0)) for r in subset])

    def split(field: str) -> "OrderedDict[str, dict[str, Any]]":
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            name = str(row["extras"].get(field, "") or "")
            groups[name or "(unknown)"].append(row)
        out: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        for name in sorted(groups):
            subset = groups[name]
            out[name] = {"n": len(subset), "click_acc": acc(subset)}
        return out

    by_ui = {ui: [r for r in rows if str(r["extras"].get("ui_type", "")) == ui] for ui in ("text", "icon")}
    return OrderedDict(
        click_acc=acc(rows),
        click_acc_text=acc(by_ui["text"]),
        click_acc_icon=acc(by_ui["icon"]),
        cost_tokens=_cost_tokens(rows),
        n=len(rows),
        n_text=len(by_ui["text"]),
        n_icon=len(by_ui["icon"]),
        per_group=split("group"),
        per_platform=split("platform"),
    )


_REDUCERS = {
    "mind2web": reduce_mind2web,
    "android_control": reduce_android_control,
    "omniact": reduce_omniact,
    "screenspot_pro": reduce_screenspot_pro,
}


def aggregate(dump_dir: Path, benchmark: Optional[str] = None) -> dict[str, Any]:
    rows, n_multi = load_rows(dump_dir)
    # Mixed dirs are rejected even under an explicit --benchmark.
    benchmark = detect_benchmark(rows, override=benchmark)
    if n_multi:
        print(f"[official_metrics] WARNING: {n_multi} task(s) had >1 trajectory (val n>1); scoring the first per task (AGG-1)", file=sys.stderr)
    metrics = _REDUCERS[benchmark](rows)
    for key in list(metrics):
        if key in _PCT_KEYS and isinstance(metrics[key], float):
            metrics[f"{key}_pct"] = round(metrics[key] * 100.0, 2)
    return OrderedDict(benchmark=benchmark, dump_dir=str(dump_dir), n_rows=len(rows), metrics=metrics)


def _fmt(value: Any, key: str = "") -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}" if key.endswith("_pct") else f"{value:.4f}"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    lines = [
        f"# Official metrics — {result['benchmark']}",
        "",
        f"Dump: `{result['dump_dir']}` ({result['n_rows']} step rows)",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for key, value in metrics.items():
        if isinstance(value, dict):
            continue
        lines.append(f"| {key} | {_fmt(value, key)} |")
    for split_key in ("per_group", "per_platform"):
        split = metrics.get(split_key)
        if not isinstance(split, dict):
            continue
        lines += ["", f"## {split_key}", "", f"| {split_key.split('_')[1]} | n | click_acc |", "|---|---|---|"]
        for name, entry in split.items():
            lines.append(f"| {name} | {entry['n']} | {_fmt(entry['click_acc'])} |")
    return "\n".join(lines) + "\n"


def render_tsv(result: dict[str, Any]) -> str:
    lines = ["metric\tvalue", f"benchmark\t{result['benchmark']}", f"n_rows\t{result['n_rows']}"]
    for key, value in result["metrics"].items():
        if isinstance(value, dict):
            for name, entry in value.items():
                lines.append(f"{key}/{name}/n\t{entry['n']}")
                lines.append(f"{key}/{name}/click_acc\t{_fmt(entry['click_acc'])}")
        else:
            lines.append(f"{key}\t{_fmt(value, key)}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dump_dir", required=True, help="VAL_DUMP_DIR with step_*.json trajectory dumps")
    parser.add_argument("--benchmark", choices=BENCHMARKS, default=None, help="override companion-signature auto-detect")
    parser.add_argument(
        "--results_dir",
        default=str(Path(__file__).resolve().parent.parent / "results"),
        help="where the markdown/tsv tables are written",
    )
    args = parser.parse_args()

    dump_dir = Path(args.dump_dir)
    try:
        result = aggregate(dump_dir, benchmark=args.benchmark)
    except (FileNotFoundError, ValueError) as error:
        print(f"[official_metrics] ERROR: {error}", file=sys.stderr)
        sys.exit(2)

    json_path = dump_dir / "official_metrics.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"official_{dump_dir.name or result['benchmark']}"
    md_path = results_dir / f"{stem}.md"
    tsv_path = results_dir / f"{stem}.tsv"
    md_path.write_text(render_markdown(result), encoding="utf-8")
    tsv_path.write_text(render_tsv(result), encoding="utf-8")

    print(render_markdown(result))
    print(f"[official_metrics] wrote {json_path}")
    print(f"[official_metrics] wrote {md_path}")
    print(f"[official_metrics] wrote {tsv_path}")


if __name__ == "__main__":
    main()
