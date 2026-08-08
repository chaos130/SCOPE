"""Pick the states the solver can actually learn from, given the challenger's budgets.

GRPO only produces a gradient when a state's group has non-zero variance, i.e.
0 < p_hat < 1: at p_hat=0 every sample fails and at p_hat=1 every sample succeeds,
so the group-relative advantage is identically zero and the state teaches nothing.
The informative band |p_hat-0.5| <= delta is a *preference* on top of that hard
requirement, not a substitute for it.

Selection:
  1. eligible  = 0 < p_hat < 1                      (hard: non-zero gradient)
  2. preferred = eligible and |p_hat-0.5| <= delta   (soft: max learning signal)
  3. take all preferred; if that yields < MIN_TASKS tasks, backfill from the
     remaining eligible states (each at its own most-learnable budget), ranked by
     |p_hat-0.5| ascending. Backfills are counted and reported, never silent.
  4. if the eligible pool still cannot reach MIN_TASKS, fail with a diagnostic:
     padding with p_hat=0 states would train on zero gradient and look like progress.

The dataloader batches TASKS while the filter selects STATES, so a task survives
if ANY of its states is selected — multi-step benchmarks get a states/task
amplification that single-step ones (omniact, screenspot_pro) do not.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

from data.budget import BUDGET_LEVELS

_BUDGET_RE = re.compile(r"budget\s*[:=]?\s*(\d+)", re.IGNORECASE)
_LEADING_INT_RE = re.compile(r"^\s*\(?\s*(\d+)")


def parse_budget(text: str):
    match = _BUDGET_RE.search(text) or _LEADING_INT_RE.match(text)
    return int(match.group(1)) if match else None


def task_of(state_uid: str) -> str:
    return state_uid.rsplit(":", 1)[0]


def challenger_budget(response: str, levels: list[int], by_level: dict) -> int:
    """The challenger's pick, clamped up to the smallest swept level >= it."""
    b = parse_budget(str(response))
    b_max = max(levels)
    if b is None or b not in levels:
        b = b_max
    swept = [lv for lv in levels if str(lv) in by_level]
    return min((lv for lv in swept if lv >= b), default=b_max)


def best_eligible_budget(levels: list[int], by_level: dict):
    """Most learnable budget for a state: 0 < p < 1, p closest to 0.5. None if all-zero/all-one."""
    eligible = [
        (abs(float(by_level[str(lv)]) - 0.5), lv)
        for lv in levels
        if str(lv) in by_level and 0.0 < float(by_level[str(lv)]) < 1.0
    ]
    return min(eligible)[1] if eligible else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round_dir", required=True)
    parser.add_argument("--delta", type=float, default=0.25)
    parser.add_argument("--min_tasks", type=int, default=16)
    args = parser.parse_args()

    with open(os.path.join(args.round_dir, "phat.json"), encoding="utf-8") as handle:
        phat = json.load(handle)

    preferred: dict[str, int] = {}       # state_uid -> budget (challenger's pick, in band)
    spare: list[tuple[float, str, int]] = []  # (|p-0.5|, state_uid, budget) eligible but out of band
    stats = {"seen": 0, "all_fail": 0, "mastered": 0, "no_phat": 0}

    for path in sorted(glob.glob(os.path.join(args.round_dir, "propose_dump", "step_*.json"))):
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
        for task in doc.get("tasks", []):
            state_uid = task["task_uid"].split("/", 1)[1]   # strip the "challenger/" prefix
            leaf = state_uid.split("/", 1)[0]
            levels = BUDGET_LEVELS.get(leaf)
            by_level = phat.get(state_uid)
            if not levels or not by_level:
                stats["no_phat"] += 1
                continue
            stats["seen"] += 1

            try:
                response = task["trajectories"][0]["steps"][0]["response"]
            except (IndexError, KeyError):
                response = ""
            b = challenger_budget(response, levels, by_level)
            p = by_level.get(str(b))
            if p is None:
                continue
            p = float(p)

            if 0.0 < p < 1.0 and abs(p - 0.5) <= args.delta:
                preferred[state_uid] = int(b)
                continue
            # The challenger's pick is unusable here; keep the state as a backfill
            # candidate at ITS most learnable budget (reported separately).
            alt = best_eligible_budget(levels, by_level)
            if alt is None:
                probs = [float(by_level[str(lv)]) for lv in levels if str(lv) in by_level]
                if probs and max(probs) <= 0.0:
                    stats["all_fail"] += 1
                elif probs and min(probs) >= 1.0:
                    stats["mastered"] += 1
                continue
            spare.append((abs(float(by_level[str(alt)]) - 0.5), state_uid, int(alt)))

    selected = dict(preferred)
    n_band_tasks = len({task_of(u) for u in selected})
    backfilled = 0
    for _, state_uid, budget in sorted(spare):
        if len({task_of(u) for u in selected}) >= args.min_tasks:
            break
        if state_uid in selected:
            continue
        selected[state_uid] = budget
        backfilled += 1

    n_tasks = len({task_of(u) for u in selected})
    out = os.path.join(args.round_dir, "budgets.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(selected, handle, ensure_ascii=False, indent=2, sort_keys=True)

    print(
        f"[propose] states={len(selected)} tasks={n_tasks} "
        f"(in-band={len(preferred)} states/{n_band_tasks} tasks, backfilled={backfilled}) -> {out}"
    )
    if n_tasks >= args.min_tasks:
        return

    frac_fail = stats["all_fail"] / max(stats["seen"], 1)
    frac_done = stats["mastered"] / max(stats["seen"], 1)
    print(
        f"[propose] ERROR: only {n_tasks} trainable task(s) < MIN_TASKS={args.min_tasks}. "
        f"Swept {stats['seen']} states: {stats['all_fail']} all-fail (p=0), "
        f"{stats['mastered']} mastered (p=1), {len(spare)} eligible-out-of-band.",
        file=sys.stderr,
    )
    if frac_fail >= 0.5:
        print(
            "[propose] CAUSE: the solver fails every sample on most states, so there is no "
            "gradient to give it. Padding with p=0 states would train on zero advantage.\n"
            "[propose] FIX: warm-start first — `bash experiments/run_ours4.sh` (dense reward, "
            "no curriculum) until success rises above 0, then run the curriculum.",
            file=sys.stderr,
        )
    elif frac_done >= 0.5:
        print(
            "[propose] CAUSE: the solver already masters most of this pool.\n"
            "[propose] FIX: the pool rotates by round (DATASET_OFFSET); raise SWEEP_N or K_ROUNDS "
            "so later rounds see unseen tasks.",
            file=sys.stderr,
        )
    else:
        print(
            f"[propose] FIX: raise SWEEP_N (single-step benchmarks need a much larger pool: "
            f"a task survives only if its one state is selected).",
            file=sys.stderr,
        )
    sys.exit(3)


if __name__ == "__main__":
    main()
