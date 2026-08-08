"""Task-level Mind2Web dataset adapter for trajectory-level GRPO.

One item = one fixed offline trajectory (states S_1..S_t), not flattened step-level
SFT examples. The rollout tokenizes each step's state_prompt; no pre-tokenization here.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import random
from typing import Any, Optional

from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from data.budget import load_budgets, make_state_uid, pool_slice, resolve_budget
from prompts.mind2web import build_step_state

# Module-wide cache for the (~245MB) candidate-score pickle so building K
# candidate-perturbation dataset variants does not reload it K times.
_SCORE_CACHE: dict[str, Any] = {}


class Mind2WebTrajectoryDataset(Dataset):
    """Load Mind2Web as task-level offline trajectories.

    Each item returns ``trajectory_data`` (fixed states + gold labels) and
    ``ground_truth``.  Per-step tokenization happens in ``rollout/trajectory_rollout.py``.
    """

    @staticmethod
    def _resolve_split_files(split_file: str) -> str | list[str]:
        """Allow comma-separated globs, e.g. test_task/*.json,test_website/*.json."""

        if "," not in split_file:
            return split_file
        return [part.strip() for part in split_file.split(",") if part.strip()]

    def __init__(
        self,
        data_path: str,
        split_file: str,
        tokenizer: PreTrainedTokenizer,
        hf_split: str = "train",
        max_prompt_length: int = 2048,
        truncation: str = "right",
        candidate_source: str = "ranked",
        score_file: Optional[str] = None,
        top_k: int = 50,
        max_candidates: int = 20,
        previous_k: int = 5,
        keep_html_brackets: bool = False,
        task_filter: str = "none",
        min_positive_ratio: float = 0.0,
        previous_action_source: str = "gold",
        gold_pin: bool = True,
        distractor_seed: Optional[int] = None,
        budget_file: Optional[str] = None,
        budget_level: Optional[int] = None,
        budget_default: str = "full",
        max_examples: int | None = None,
        example_offset: int = 0,
    ) -> None:
        """Mind2Web task-level dataset.

        Args:
            previous_action_source: how the rollout adapter builds the
                "Previous actions" block at step i.
                - "gold": use the dataset's annotated history `action_reprs[:i]`
                  (strict offline; same prompt for every rollout sample).
                - "policy": rebuild from the policy's own sampled actions
                  `context.generated_actions[:i]` (semi-online; trajectories
                  diverge across rollouts; tree_repr/DOM is still fixed).
        """

        if previous_action_source not in {"gold", "policy"}:
            raise ValueError(f"Unsupported previous_action_source: {previous_action_source}")

        # Tokenizer kept for API parity with ``create_dataset``; rollout re-tokenizes per step.
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.candidate_source = candidate_source
        self.top_k = top_k
        self.max_candidates = max_candidates
        self.previous_k = previous_k
        self.keep_html_brackets = keep_html_brackets
        self.task_filter = task_filter
        self.min_positive_ratio = min_positive_ratio
        self.previous_action_source = previous_action_source
        # distractor_seed != None: at a FIXED budget, randomly subsample which
        # distractors (negatives) fill the candidate set (gold still pinned),
        # seeded deterministically per (state, distractor_seed). Building K
        # variants with different seeds gives a CONTEXT-PERTURBATION group whose
        # within-group variance comes from candidate COMPOSITION, not budget
        # difficulty — the difficulty-controlled version of CPG-RL.
        self.distractor_seed = distractor_seed
        # gold_pin=True (default; the only valid training setting): pin the gold node
        # into the candidate set before rank/max_candidates truncation so a correct
        # policy is never made impossible by pruning. Never train with gold_pin=False.
        self.gold_pin = bool(gold_pin)
        # Challenger-curriculum observation budgets: per-state budgets (budget_file)
        # apply to the train split only; a uniform budget_level applies on any split.
        self.budget_level = int(budget_level) if budget_level is not None else None
        self.budget_default = budget_default
        self._budgets = load_budgets(budget_file) if hf_split == "train" else {}
        self._drop_unbudgeted = budget_default == "drop" and bool(self._budgets)

        self.candidate_results = self._load_candidate_results(score_file)
        resolved_files = self._resolve_split_files(split_file)
        print(f"Loading Mind2Web {hf_split} dataset from: {split_file}", flush=True)
        self.dataset = load_dataset(
            data_path,
            data_files={hf_split: resolved_files},
            split=hf_split,
        )
        print(f"Loaded Mind2Web {hf_split} dataset: {len(self.dataset)} tasks", flush=True)
        self.task_indices = pool_slice(
            self._build_task_indices(), example_offset, max_examples, self._drop_unbudgeted
        )

    @staticmethod
    def _load_candidate_results(score_file: Optional[str]) -> Optional[dict[str, Any]]:
        """Load optional Mind2Web candidate-generation scores/ranks.

        The score pickle is ~245MB; cache it module-wide so building K
        candidate-perturbation variants (K dataset instances over the same
        split) does not reload it K times.
        """

        if not score_file:
            return None
        if score_file in _SCORE_CACHE:
            return _SCORE_CACHE[score_file]
        with open(score_file, "rb") as file:
            data = pickle.load(file)
        _SCORE_CACHE[score_file] = data
        return data

    def _build_task_indices(self) -> list[int]:
        """Apply task-level filters without breaking trajectory structure."""

        task_indices: list[int] = []
        for index, task in enumerate(self.dataset):
            valid_mask = [len(action.get("pos_candidates", [])) > 0 for action in task["actions"]]
            if self.task_filter == "all_positive" and not all(valid_mask):
                continue
            if self.task_filter == "min_positive_ratio":
                ratio = sum(valid_mask) / max(len(valid_mask), 1)
                if ratio < self.min_positive_ratio:
                    continue
            if self._drop_unbudgeted and not any(
                make_state_uid("mind2web", task["annotation_id"], i) in self._budgets
                for i in range(len(task["actions"]))
            ):
                continue
            task_indices.append(index)
        return task_indices

    def __len__(self) -> int:
        return len(self.task_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        task = self.dataset[self.task_indices[index]]
        trajectory_data = self._build_trajectory_data(task)
        return {
            "ground_truth": json.dumps(trajectory_data["gold_trajectory"], ensure_ascii=False),
            "trajectory_data": trajectory_data,
        }

    def _build_trajectory_data(self, task: dict[str, Any]) -> dict[str, Any]:
        """Convert one raw Mind2Web task into fixed rollout states."""

        steps = []
        gold_trajectory = []
        action_reprs = task.get("action_reprs", [])
        for step_index, action in enumerate(task["actions"]):
            uid = make_state_uid("mind2web", task["annotation_id"], step_index)
            b = resolve_budget(self._budgets, uid, self.budget_level, "mind2web")
            if b is None and self._drop_unbudgeted:
                continue
            sample = {
                "website": task["website"],
                "confirmed_task": task["confirmed_task"],
                "annotation_id": task["annotation_id"],
                "previous_actions": action_reprs[:step_index],
                "action_uid": action["action_uid"],
                "operation": action["operation"],
                "pos_candidates": self._candidates_with_rank(task["annotation_id"], action, "pos_candidates"),
                "neg_candidates": self._candidates_with_rank(task["annotation_id"], action, "neg_candidates"),
                "cleaned_html": action["cleaned_html"],
            }
            candidate_ids = self._select_candidate_ids(sample, max_candidates=b)
            state = build_step_state(
                sample,
                candidate_ids=candidate_ids,
                previous_k=self.previous_k,
                keep_html_brackets=self.keep_html_brackets,
            )

            pos_ids = [candidate["backend_node_id"] for candidate in sample["pos_candidates"]]
            target_action = (
                sample["operation"]["op"] + " " + sample["operation"].get("value", "")
            ).strip()
            # Keep only fields downstream code (rollout / reward) needs.  In
            # particular, drop `cleaned_html`, full pos/neg candidate objects:
            # they balloon the DataProto and Ray serialization once carried
            # through `trajectory_data` -> step rows.
            step_payload = {
                "step_index": step_index,
                "action_uid": sample["action_uid"],
                "previous_actions": sample["previous_actions"],
                "candidate_ids": candidate_ids,
                # `tree_repr` is the fixed DOM half of the state prompt; we
                # keep it so the rollout adapter can rebuild `state_prompt`
                # under `previous_action_source="policy"`.
                "tree_repr": state["tree_repr"],
                "state_prompt": state["state_prompt"],
                "choices": state["choices"],
                "pos_ids": pos_ids,
                "operation": sample["operation"],
                "target_action": target_action,
                "seq_target": state["seq_target"],
                "valid_positive": len(pos_ids) > 0,
            }
            steps.append(step_payload)
            gold_trajectory.append(
                {
                    "step_index": step_index,
                    "action_uid": sample["action_uid"],
                    "pos_ids": pos_ids,
                    "operation": sample["operation"],
                    "target_action": target_action,
                    "seq_target": state["seq_target"],
                    "valid_positive": len(pos_ids) > 0,
                }
            )

        return {
            "annotation_id": task["annotation_id"],
            "website": task["website"],
            "domain": task.get("domain"),
            "subdomain": task.get("subdomain"),
            "confirmed_task": task["confirmed_task"],
            "gold_action_reprs": action_reprs,
            "steps": steps,
            "gold_trajectory": gold_trajectory,
            # Rollout adapter reads these to decide whether to keep the
            # dataset's gold state_prompt or rebuild seq_input each step from
            # the policy's own action history.
            "previous_action_source": self.previous_action_source,
            "previous_k": self.previous_k,
            "benchmark": "mind2web",
        }

    def _candidates_with_rank(self, annotation_id: str, action: dict[str, Any], key: str) -> list[dict[str, Any]]:
        """Attach candidate rank/score from Mind2Web candidate-generation output."""

        candidates = [dict(candidate) for candidate in action.get(key, [])]
        if self.candidate_results is None:
            return candidates

        sample_id = f"{annotation_id}_{action['action_uid']}"
        scores = self.candidate_results.get("scores", {}).get(sample_id, {})
        ranks = self.candidate_results.get("ranks", {}).get(sample_id, {})
        for candidate in candidates:
            candidate_id = candidate["backend_node_id"]
            if candidate_id in scores:
                candidate["score"] = scores[candidate_id]
            if candidate_id in ranks:
                candidate["rank"] = ranks[candidate_id]
        return candidates

    def _select_candidate_ids(
        self, sample: dict[str, Any], max_candidates: Optional[int] = None
    ) -> list[str]:
        """Select the candidate ids used to prune the DOM for this fixed state."""

        limit = int(max_candidates) if max_candidates is not None else self.max_candidates
        pos_candidates = sample.get("pos_candidates", [])
        neg_candidates = sample.get("neg_candidates", [])
        # Gold-pin positives before rank filtering/truncation.  Otherwise a
        # correct policy can become impossible before generation because the
        # gold node was ranked below top_k or cut by max_candidates.
        # When gold_pin is False (cartography control only), positives are NOT
        # pre-pinned; they compete on rank with negatives below and may be cut.
        candidate_ids: list[str] = []
        if self.gold_pin:
            for candidate in pos_candidates:
                candidate_id = candidate["backend_node_id"]
                if candidate_id not in candidate_ids:
                    candidate_ids.append(candidate_id)
                if len(candidate_ids) >= limit:
                    return candidate_ids

        if self.candidate_source == "ranked" and self.candidate_results is not None:
            all_candidates = [
                candidate
                for candidate in [*pos_candidates, *neg_candidates]
                if candidate.get("rank", 10**9) < self.top_k
            ]
        elif self.candidate_source in {"raw", "ranked"}:
            # If ranked mode is requested without a score file, fall back to raw
            # candidates so the DOM state is still constructible.
            all_candidates = [*pos_candidates, *neg_candidates]
        else:
            raise ValueError(f"Unsupported Mind2Web candidate_source: {self.candidate_source}")

        # Distractor-subsample mode: at a FIXED budget, fill the remaining slots
        # from a SEEDED-shuffled distractor pool instead of strict rank order, so
        # different distractor_seed values keep different distractor subsets
        # (gold still pinned, same count -> difficulty held constant).
        if self.distractor_seed is not None:
            remaining = [c for c in all_candidates if c["backend_node_id"] not in candidate_ids]
            key = repr(sorted(c["backend_node_id"] for c in remaining)) + f":{self.distractor_seed}"
            seed = int(hashlib.md5(key.encode()).hexdigest()[:12], 16)
            random.Random(seed).shuffle(remaining)
            all_candidates = remaining

        for candidate in all_candidates:
            candidate_id = candidate["backend_node_id"]
            if candidate_id not in candidate_ids:
                candidate_ids.append(candidate_id)
            if len(candidate_ids) >= limit:
                break
        return candidate_ids
