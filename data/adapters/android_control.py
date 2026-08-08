"""AndroidControl adapter for the shared trajectory dataset contract.

Grounded actions are rendered as Element/Action/Value targets.  Gesture or
non-grounded actions carry AndroidControl-specific metadata for
``rewards/android_control.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import zipfile
from typing import Any, Optional

from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from data.budget import load_budgets, make_state_uid, pool_slice, resolve_budget
from prompts.android_control import build_ac_step_state

ELEMENT_GROUNDED_TYPES = {"click", "type", "long_press"}
GESTURE_TYPES = {"scroll", "open_app", "navigate_home", "navigate_back", "wait", "status"}
_ACTION_TYPE_ALIASES = {"input_text": "type"}


class AndroidControlDataset(Dataset):
    """Load AndroidControl as task-level offline trajectories (mobile modality).

    One dataset item == one episode == one fixed offline trajectory whose states
    are (a11y-tree text + instruction).  ``__getitem__`` returns the SAME shape
    as ``Mind2WebTrajectoryDataset.__getitem__``:
        {"ground_truth": <json str>, "trajectory_data": <dict>}.
    """

    def __init__(
        self,
        data_path: str,
        split_file: str,
        tokenizer: PreTrainedTokenizer,
        hf_split: str = "train",
        max_prompt_length: int = 2048,
        truncation: str = "right",
        instruction_level: str = "low",
        max_elements: int = 60,
        include_invisible: bool = False,
        previous_k: int = 5,
        previous_action_source: str = "gold",
        task_filter: str = "none",
        budget_file: Optional[str] = None,
        budget_level: Optional[int] = None,
        budget_default: str = "full",
        max_examples: int | None = None,
        example_offset: int = 0,
    ) -> None:
        if previous_action_source not in {"gold", "policy"}:
            raise ValueError(f"Unsupported previous_action_source: {previous_action_source}")
        if instruction_level not in {"low", "high"}:
            raise ValueError(f"Unsupported instruction_level: {instruction_level}")

        # Tokenizer kept for API parity with create_dataset(); rollout re-tokenizes per step.
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.instruction_level = instruction_level
        self.max_elements = max_elements
        self.include_invisible = include_invisible
        self.previous_k = previous_k
        self.previous_action_source = previous_action_source
        self.task_filter = task_filter
        # Challenger-curriculum history budgets: per-state budgets (budget_file)
        # apply to the train split only; a uniform budget_level applies on any split.
        self.budget_level = int(budget_level) if budget_level is not None else None
        self.budget_default = budget_default
        self._budgets = load_budgets(budget_file) if hf_split == "train" else {}
        self._drop_unbudgeted = budget_default == "drop" and bool(self._budgets)

        # a11y forests live in the parsed mirror's all_forest_dict.zip (one pkl
        # per screenshot). Opened lazily; only the central directory sits in RAM
        # and each per-step pkl is decompressed on demand in __getitem__.
        self._forest_zip_path = os.path.join(data_path, "all_forest_dict.zip")
        self._forest_zf: Optional[zipfile.ZipFile] = None

        print(f"Loading AndroidControl {hf_split} dataset from: {data_path} ({split_file})", flush=True)
        self.episodes = self._apply_split(self._load_episodes(data_path, split_file, hf_split), data_path, hf_split)
        print(f"Loaded AndroidControl {hf_split}: {len(self.episodes)} episodes", flush=True)
        self.task_indices = pool_slice(
            self._build_task_indices(), example_offset, max_examples, self._drop_unbudgeted
        )

    # ------------------------------------------------------------------ loading
    def _load_episodes(self, data_path: str, split_file: str, hf_split: str) -> list[dict[str, Any]]:
        """Load episodes as a list of dicts.

        We deliberately support two on-disk layouts because the public mirrors
        differ; ``--inspect`` tells you which one you have.
        """
        # Route B (HF parsed mirror) usually loads through `datasets`. We try the
        # HF loader first; if `split_file` points at a jsonl/parquet we use it.
        try:
            from datasets import load_dataset

            if split_file and ("," not in split_file):
                ds = load_dataset(data_path, data_files={hf_split: split_file}, split=hf_split)
            else:
                ds = load_dataset(data_path, split=hf_split)
            return [self._coerce_episode(dict(row)) for row in ds]
        except Exception as exc:  # noqa: BLE001
            print(f"[android_control] HF loader path failed ({exc!r}); trying jsonl/pkl.", flush=True)

        # Fallback: a JSONL file of episodes (one episode dict per line), the
        # layout produced by several community converters.
        path = split_file if os.path.isabs(split_file) else os.path.join(data_path, split_file)
        episodes: list[dict[str, Any]] = []
        if path.endswith(".pkl"):
            with open(path, "rb") as fh:
                raw = pickle.load(fh)
            episodes = [self._coerce_episode(e) for e in raw]
        else:  # treat as jsonl
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        episodes.append(self._coerce_episode(json.loads(line)))
        return episodes

    @staticmethod
    def _coerce_episode(row: dict[str, Any]) -> dict[str, Any]:
        """Normalize one raw record to the fields this adapter reads.

        # ASSUMPTION: raw episode exposes (verbatim names from the GCS README /
        # paper):
        #   episode_id, goal, accessibility_trees (list, len == n_states),
        #   actions (list[str-json or dict], len == n_states-1),
        #   step_instructions (list[str], len == n_actions).
        # The parsed HF mirror may name these differently (e.g. 'instruction'
        # for goal, 'a11y_tree'/'tree' for accessibility_trees). Map here once.
        """
        def first(*keys, default=None):
            for k in keys:
                if k in row and row[k] is not None:
                    return row[k]
            return default

        return {
            "episode_id": first("episode_id", "id", default=None),
            # HL goal for the whole episode.
            "goal": first("goal", "instruction", "high_level_instruction", default=""),
            # Per-state accessibility trees (parsed mirror: list of element lists).
            "accessibility_trees": first("accessibility_trees", "a11y_trees", "trees", "accessibility_tree", default=[]),
            # Per-transition actions.
            "actions": first("actions", "action", default=[]),
            # Per-transition low-level instructions.
            "step_instructions": first("step_instructions", "low_level_instructions", "step_instruction", default=[]),
            # Optional generalization-split tags (used only for logging/filtering).
            "app": first("app", "app_name", default=None),
            "category": first("category", "app_category", default=None),
        }

    @staticmethod
    def _apply_split(episodes: list[dict[str, Any]], data_path: str, hf_split: str) -> list[dict[str, Any]]:
        """Filter episodes to the requested split so val never equals train.

        Prefers the official episode-id lists in ``<data_path>/splits.json``
        (fetched by download_android_control.py --route splits). Fallback:
        deterministic md5(episode_id) % 100 hash — buckets 0-1 (~2%) hold out
        as validation/test, the rest train.
        """
        split = hf_split if hf_split in {"train", "validation", "test"} else "validation"
        splits_path = os.path.join(data_path, "splits.json")
        if os.path.exists(splits_path):
            with open(splits_path, "r", encoding="utf-8") as fh:
                split_ids = {str(i) for i in json.load(fh)[split]}
            kept = [ep for ep in episodes if str(ep.get("episode_id")) in split_ids]
            print(f"[android_control] splits.json {split}: kept {len(kept)}/{len(episodes)} episodes", flush=True)
        else:
            def bucket(ep: dict[str, Any]) -> int:
                return int(hashlib.md5(str(ep.get("episode_id")).encode()).hexdigest(), 16) % 100

            kept = [ep for ep in episodes if (bucket(ep) < 2) == (split != "train")]
            print(f"[android_control] hash split {split}: kept {len(kept)}/{len(episodes)} episodes", flush=True)
        return kept

    # ------------------------------------------------------------- a11y forests
    def _forest_zip(self) -> Optional[zipfile.ZipFile]:
        if self._forest_zf is None and os.path.exists(self._forest_zip_path):
            self._forest_zf = zipfile.ZipFile(self._forest_zip_path)
        return self._forest_zf

    def _load_forest(self, episode_id: Any, step_index: int) -> Any:
        """Per-state a11y forest from all_forest_dict.zip, or None if unavailable.

        Missing zip or missing entry degrades gracefully: the step renders with
        an empty tree, stays non-grounded, and the reward falls back to the
        the coordinate-distance fallback rule instead of bbox containment.
        """
        zf = self._forest_zip()
        if zf is None:
            return None
        name = f"all_forest_dict/android_control_episode_[{episode_id}]_{step_index}.pkl"
        try:
            with zf.open(name) as fh:
                return pickle.load(fh)
        except KeyError:
            return None

    def __getstate__(self) -> dict[str, Any]:
        # ZipFile handles cannot cross dataloader-worker pickling; reopen lazily.
        state = dict(self.__dict__)
        state["_forest_zf"] = None
        return state

    def _build_task_indices(self) -> list[int]:
        """Optional task-level filtering that preserves trajectory structure."""
        indices: list[int] = []
        for i, ep in enumerate(self.episodes):
            n_actions = len(self._as_action_list(ep["actions"]))
            if n_actions == 0:
                continue  # empty episode -> nothing to roll out
            if self.task_filter == "all_grounded":
                acts = self._as_action_list(ep["actions"])
                if not all(self._normalize_action(a)["action_type"] in ELEMENT_GROUNDED_TYPES for a in acts):
                    continue
            if self._drop_unbudgeted and not any(
                make_state_uid("android_control", str(ep.get("episode_id")), i2) in self._budgets
                for i2 in range(n_actions)
            ):
                continue
            indices.append(i)
        return indices

    def __len__(self) -> int:
        return len(self.task_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode = self.episodes[self.task_indices[index]]
        trajectory_data = self._build_trajectory_data(episode)
        # Identical envelope to Mind2WebTrajectoryDataset.__getitem__.
        return {
            "ground_truth": json.dumps(trajectory_data["gold_trajectory"], ensure_ascii=False),
            "trajectory_data": trajectory_data,
        }

    # ------------------------------------------------------------- core builder
    def _build_trajectory_data(self, episode: dict[str, Any]) -> dict[str, Any]:
        """Convert one AndroidControl episode into fixed rollout states.

        Emits EXACTLY the Mind2Web ``trajectory_data`` contract keys plus a few
        AndroidControl-only extras (``ac_action`` etc.) that the reward variant
        reads and the generic reward ignores.
        """
        goal = episode["goal"]
        actions = self._as_action_list(episode["actions"])
        a11y_trees = episode["accessibility_trees"] or []
        step_instructions = episode.get("step_instructions") or []

        steps: list[dict[str, Any]] = []
        gold_trajectory: list[dict[str, Any]] = []
        previous_actions_repr: list[str] = []

        n_steps = len(actions)  # one action per transition; state[i] precedes action[i]
        for step_index in range(n_steps):
            raw_action = self._normalize_action(actions[step_index])
            target_action = self._action_repr(raw_action)
            # Budgeted history needs previous_action_source="gold" (the default):
            # the accumulator below must stay gold-aligned across skipped steps.
            uid = make_state_uid("android_control", str(episode.get("episode_id")), step_index)
            b = resolve_budget(self._budgets, uid, self.budget_level, "android_control")
            if b is None and self._drop_unbudgeted:
                previous_actions_repr.append(target_action)
                continue
            # a11y_trees[step_index] is the tree of the state from which
            # actions[step_index] was taken (len(a11y_trees)==n_steps+1); the
            # parsed jsonl carries no inline trees, so fall back to the lazily
            # indexed all_forest_dict.zip per-state pkl.
            tree_obj = a11y_trees[step_index] if step_index < len(a11y_trees) else None
            if not tree_obj:
                tree_obj = self._load_forest(episode.get("episode_id"), step_index) or []
            low_level = step_instructions[step_index] if step_index < len(step_instructions) else ""

            instruction = goal if self.instruction_level == "high" else (low_level or goal)

            # Build the a11y element list + the Element/Action/Value gold target.
            state = build_ac_step_state(
                tree_obj=tree_obj,
                goal=goal,
                instruction=instruction,
                previous_actions=previous_actions_repr,
                action=raw_action,
                previous_k=(b if b is not None else self.previous_k),
                max_elements=self.max_elements,
                include_invisible=self.include_invisible,
            )

            step_payload = {
                "step_index": step_index,
                # action_uid: AndroidControl has no per-step uid; synthesize a
                # stable one from episode+index so rollout grouping keys are unique.
                "action_uid": f"{episode.get('episode_id')}_{step_index}",
                "previous_actions": list(previous_actions_repr[:step_index]),
                # The "candidate ids" here are the rendered element ids (0..N-1).
                "candidate_ids": state["candidate_ids"],
                "tree_repr": state["tree_repr"],
                "state_prompt": state["state_prompt"],
                "system_prompt": state["system_prompt"],
                "choices": state["choices"],
                # pos_ids: the grounded element id (single-element list) or [].
                "pos_ids": state["pos_ids"],
                "operation": state["operation"],
                "target_action": target_action,
                "seq_target": state["seq_target"],
                "valid_positive": len(state["pos_ids"]) > 0,
                # ---- AndroidControl-only extras for the reward VARIANT ----
                # These let rewards/android_control.py do coordinate / direction /
                # app_name / type-text matching for non-grounded actions WITHOUT
                # touching the generic Element/Action/Value reward.
                "ac_action": raw_action,                      # full raw action dict
                "ac_target_element": state["target_element"],  # bbox+desc or None
                "ac_is_grounded": state["is_grounded"],         # bucket flag
                "ac_candidate_bboxes": state["candidate_bboxes"],  # id -> bbox for point resolution
                "ac_screen_wh": state["screen_wh"],             # (w,h) for tolerance
            }
            steps.append(step_payload)
            gold_trajectory.append(
                {
                    "step_index": step_index,
                    "action_uid": step_payload["action_uid"],
                    "pos_ids": state["pos_ids"],
                    "operation": state["operation"],
                    "target_action": target_action,
                    "seq_target": state["seq_target"],
                    "valid_positive": step_payload["valid_positive"],
                    "ac_action": raw_action,
                    "ac_target_element": state["target_element"],
                    "ac_is_grounded": state["is_grounded"],
                    "ac_screen_wh": state["screen_wh"],
                }
            )
            previous_actions_repr.append(target_action)

        return {
            # Mind2Web contract keys (renamed semantics for mobile, same shape):
            "annotation_id": str(episode.get("episode_id")),  # task id (str)
            "website": episode.get("app") or "android",        # reuse 'website' slot for the app
            "domain": episode.get("category"),                 # domain|null
            "subdomain": None,
            "confirmed_task": goal,                             # the HL goal
            "gold_action_reprs": [s["target_action"] for s in steps],
            "steps": steps,
            "gold_trajectory": gold_trajectory,
            "previous_action_source": self.previous_action_source,
            "previous_k": self.previous_k,
            "system_prompt": state["system_prompt"] if steps else None,
            # AndroidControl provenance (logging only):
            "benchmark": "android_control",
            "instruction_level": self.instruction_level,
        }

    # ----------------------------------------------------------- action helpers
    @staticmethod
    def _as_action_list(actions: Any) -> list[Any]:
        if actions is None:
            return []
        if isinstance(actions, (list, tuple)):
            return list(actions)
        return [actions]

    @staticmethod
    def _normalize_action(action: Any) -> dict[str, Any]:
        """Parse one raw action into a dict keyed by ``action_type``.

        # ASSUMPTION: actions arrive either as a JSON string or a dict with an
        # 'action_type' key (verbatim, per Table 6 / GCS README). input_text is
        # aliased to type; parsed HF input_text records usually do not include x/y.
        """
        if isinstance(action, str):
            try:
                action = json.loads(action)
            except json.JSONDecodeError:
                action = {"action_type": "unknown", "_raw": action}
        if not isinstance(action, dict):
            action = {"action_type": "unknown", "_raw": str(action)}
        a = dict(action)
        at = str(a.get("action_type", "unknown"))
        a["action_type"] = _ACTION_TYPE_ALIASES.get(at, at)
        return a

    @staticmethod
    def _action_repr(action: dict[str, Any]) -> str:
        """Human-readable previous-action string (for the history block)."""
        at = action.get("action_type", "unknown")
        if at in {"click", "long_press"}:
            return f"{at} ({action.get('x')}, {action.get('y')})"
        if at == "type":
            return f"type \"{action.get('text', '')}\""
        if at == "scroll":
            return f"scroll {action.get('direction', '')}"
        if at == "open_app":
            return f"open_app {action.get('app_name', '')}"
        if at == "status":
            return f"status {action.get('goal_status', '')}"
        return at
