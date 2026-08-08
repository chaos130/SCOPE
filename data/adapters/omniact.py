"""OmniACT adapter for the shared trajectory dataset contract.

Each task is modeled as one step whose target is a PyAutoGUI script.  The reward
variant parses that script directly instead of using Element/Action/Value.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from data.budget import load_budgets, make_state_uid, omniact_gold_elem_ids, pool_slice, resolve_budget
from prompts.omniact import OMNIACT_POLICY_SYSTEM, build_omniact_state_prompt
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer


_PYAUTOGUI_LINE_RE = re.compile(r"pyautogui\.([A-Za-z_]+)\s*\((.*)\)\s*$")
_COORD_RE = re.compile(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")
_CLICK_ACTIONS = {"click", "rightClick", "doubleClick", "moveTo", "dragTo"}


def parse_pyautogui_script(script: str) -> list[dict[str, Any]]:
    """Parse a gold/predicted PyAutoGUI script into structured calls.

    Returns a list of {"fn": str, "args_raw": str, "x": float|None, "y": float|None}.
    Lines that are not ``pyautogui.<fn>(...)`` are ignored (matches eval.py,
    which keeps only tokens starting with 'pyautogui').
    """

    calls: list[dict[str, Any]] = []
    for raw_line in script.splitlines():
        line = raw_line.strip()
        match = _PYAUTOGUI_LINE_RE.search(line)
        if not match:
            continue
        fn = match.group(1)
        args_raw = match.group(2).strip()
        x = y = None
        if fn in _CLICK_ACTIONS:
            coord = _COORD_RE.match(args_raw)
            if coord:
                x = float(coord.group(1))
                y = float(coord.group(2))
        calls.append({"fn": fn, "args_raw": args_raw, "x": x, "y": y})
    return calls


class OmniACTDataset(Dataset):
    """Load OmniACT as single-step offline trajectories (desktop).

    Each item returns ``{"ground_truth": json, "trajectory_data": {...}}`` with
    the exact Mind2Web trajectory_data contract, so the generic rollout/reward
    plumbing applies.  The reward itself is the OmniACT variant (rewards/omniact.py).
    """

    def __init__(
        self,
        data_path: str,
        split_file: str,
        tokenizer: PreTrainedTokenizer,
        hf_split: str = "train",
        max_prompt_length: int = 2048,
        truncation: str = "right",
        observation_source: str = "box",
        max_elements: int = 80,
        budget_file: Optional[str] = None,
        budget_level: Optional[int] = None,
        budget_default: str = "full",
        max_examples: int | None = None,
        example_offset: int = 0,
        **_ignored: Any,
    ) -> None:
        """OmniACT single-step dataset.

        Args:
            data_path: repo-root that the index file paths are relative to
                (the ``--out-dir`` of download_omniact.py).
            split_file: which index JSON to load — "train.json" / "val.json" /
                "test.json" (a path relative to ``data_path``, or absolute).
            observation_source: how to build the fixed observation block.
                - "box":  element list = the bounding-box metadata as a text
                  list of (elem_id, center_x, center_y) entries.
                  # ASSUMPTION: box.json carries usable element labels; if not,
                  # only coordinates are listed.  Verify a couple files.
                - "none": no element list (pure task; image-only agents would
                  attach the screenshot themselves — NOT handled here, text-only).
            max_elements: cap on listed elements to bound prompt length.
        """

        if observation_source not in {"box", "none"}:
            raise ValueError(f"Unsupported observation_source: {observation_source}")

        # Tokenizer kept for API parity with ``create_dataset``; rollout re-tokenizes per step.
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.observation_source = observation_source
        self.max_elements = max_elements
        # Challenger-curriculum element-list budgets: per-state budgets (budget_file)
        # apply to the train split only; a uniform budget_level applies on any split.
        self.budget_level = int(budget_level) if budget_level is not None else None
        self.budget_default = budget_default
        self._budgets = load_budgets(budget_file) if hf_split == "train" else {}
        self._drop_unbudgeted = budget_default == "drop" and bool(self._budgets)

        self.data_root = Path(data_path).expanduser().resolve()
        index_path = Path(split_file)
        if not index_path.is_absolute():
            index_path = self.data_root / split_file
        print(f"Loading OmniACT {hf_split} index from: {index_path}", flush=True)
        with open(index_path, "r", encoding="utf-8") as handle:
            raw_index = json.load(handle)

        # train/val/test.json are dicts keyed by integer-strings "0".."N".
        # Sort numerically for a stable, reproducible order.
        if isinstance(raw_index, dict):
            keys = sorted(raw_index.keys(), key=lambda k: int(k) if str(k).isdigit() else k)
            records = [raw_index[k] for k in keys]
        elif isinstance(raw_index, list):  # defensive: tolerate a list form
            records = list(raw_index)
        else:
            raise ValueError(f"Unexpected OmniACT index type: {type(raw_index)}")
        # Keep the ORIGINAL enumeration index alongside each record: the
        # `record.get("id", index)` task_uid fallback must survive filtering.
        indexed = list(enumerate(records))
        if self._drop_unbudgeted:
            indexed = [
                (i, r)
                for i, r in indexed
                if make_state_uid("omniact", str(r.get("id", i)), 0) in self._budgets
            ]
        indexed = pool_slice(indexed, example_offset, max_examples, self._drop_unbudgeted)
        self.records = [r for _, r in indexed]
        self.record_indices = [i for i, _ in indexed]
        print(f"Loaded OmniACT {hf_split} dataset: {len(self.records)} tasks", flush=True)

    def __len__(self) -> int:
        return len(self.records)

    # -- file helpers --------------------------------------------------------

    def _abs(self, rel_path: str) -> Path:
        """Resolve an index-relative path against the repo root."""

        p = Path(rel_path)
        return p if p.is_absolute() else (self.data_root / rel_path)

    def _existing_abs(self, rel_path: str, *, kind: str = "generic") -> Path:
        """Resolve an index path, tolerating OmniACT's screen_1 vs screen1 names."""

        path = self._abs(rel_path)
        if path.exists():
            return path

        p = Path(rel_path)
        stem = p.stem
        suffix = p.suffix
        candidates: list[Path] = []

        if kind == "box":
            # Index: data/metadata/web/boxes/asics/screen_1.json
            # Files: data/metadata/web/boxes/asics/screen1_boxes.json
            compact_stem = stem.replace("_", "")
            candidates.append(self.data_root / p.with_name(f"{compact_stem}_boxes{suffix}"))
            if stem.endswith("_boxes"):
                candidates.append(self.data_root / p.with_name(f"{stem[:-6]}{suffix}"))
        elif kind == "image":
            # Index: data/data/web/asics/screen_1.png
            # Files: data/data/web/asics/screen1.png
            candidates.append(self.data_root / p.with_name(f"{stem.replace('_', '')}{suffix}"))

        for candidate in candidates:
            if candidate.exists():
                return candidate
        return path

    def _read_task_file(self, rel_task_path: str) -> tuple[str, str]:
        """Return (task_description, gold_script).

        eval.py uses ``read().strip().split('\\n')[2:]`` for the gold script, i.e.
        the first TWO lines are a task header + a script header, and the rest is
        the PyAutoGUI script.
        # ASSUMPTION: line0 holds the NL task (possibly "Task: ..."), line1 is a
        # script header.  We strip a leading "Task:"/"Output Script:" if present.
        """

        text = self._existing_abs(rel_task_path).read_text(encoding="utf-8").strip()
        lines = text.split("\n")
        if len(lines) < 3:
            # Degenerate file; treat whole thing as script, empty description.
            return "", "\n".join(line for line in lines if "pyautogui" in line)

        desc = lines[0].strip()
        desc = re.sub(r"^\s*Task\s*:\s*", "", desc, flags=re.IGNORECASE).strip()
        gold_script = "\n".join(lines[2:]).strip()
        return desc, gold_script

    def _read_box_file(self, rel_box_path: str) -> dict[str, Any]:
        """Return the box metadata dict { elem_id: {top_left, bottom_right} }.

        Used by the reward variant for coordinate tolerance; also (optionally)
        rendered into the observation block.  Missing files -> {} (some web
        tasks may lack box metadata).
        """

        try:
            with open(self._existing_abs(rel_box_path, kind="box"), "r", encoding="utf-8") as handle:
                box = json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        return box if isinstance(box, dict) else {}

    # -- observation rendering ----------------------------------------------

    def _build_element_list_repr(self, box: dict[str, Any]) -> str:
        """Render box metadata as a compact text element list (the 'tree_repr').

        Format per line:  ``(id=<elem_id> <label?> center=(cx,cy) box=(x0,y0,x1,y1))``
        # ASSUMPTION: element labels (if any) live under a 'label'/'text'/'name'
        # key.  Verify: inspect a box.json; adjust _label_of if keys differ.
        """

        if self.observation_source == "none" or not box:
            return "UI elements: (none provided)"

        lines = ["UI elements (id, label, center pixel, bbox):"]
        for count, (elem_id, meta) in enumerate(box.items()):
            if count >= self.max_elements:
                lines.append(f"... ({len(box) - self.max_elements} more elements omitted)")
                break
            if not isinstance(meta, dict):
                continue
            tl = meta.get("top_left")
            br = meta.get("bottom_right")
            if not (isinstance(tl, (list, tuple)) and isinstance(br, (list, tuple))):
                continue
            cx = (tl[0] + br[0]) / 2.0
            cy = (tl[1] + br[1]) / 2.0
            label = self._label_of(meta)
            label_str = f" {label}" if label else ""
            lines.append(
                f"(id={elem_id}{label_str} center=({int(cx)},{int(cy)}) "
                f"box=({int(tl[0])},{int(tl[1])},{int(br[0])},{int(br[1])}))"
            )
        return "\n".join(lines)

    @staticmethod
    def _label_of(meta: dict[str, Any]) -> Optional[str]:
        for key in ("label", "text", "name", "type", "ocr"):
            value = meta.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    # -- contract emission ---------------------------------------------------

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        trajectory_data = self._build_trajectory_data(self.record_indices[index], record)
        return {
            "ground_truth": json.dumps(trajectory_data["gold_trajectory"], ensure_ascii=False),
            "trajectory_data": trajectory_data,
        }

    def _build_trajectory_data(self, index: int, record: dict[str, Any]) -> dict[str, Any]:
        """Convert one OmniACT task into a SINGLE-step fixed trajectory."""

        task_desc, gold_script = self._read_task_file(record["task"])
        box = self._read_box_file(record["box"]) if record.get("box") else {}
        gold_calls = parse_pyautogui_script(gold_script)

        task_uid = str(record.get("id", index))
        b = resolve_budget(
            self._budgets, make_state_uid("omniact", task_uid, 0), self.budget_level, "omniact"
        )
        box_view = box
        if b is not None:
            # Compress the RENDERED element list only, gold inclusion guaranteed;
            # operation["boxes"] below stays the full dict (reward tolerance unchanged).
            # Kept elements stay in ORIGINAL box.json order — prepending gold_ids
            # would put the gold at position 0 at every level, a positional
            # shortcut ("click the first listed element") that cannot transfer
            # to the uncompressed headline eval.
            gold_ids = omniact_gold_elem_ids(gold_calls, box)
            limit = max(b, len(gold_ids))
            keep = list(box)[:limit]
            missing = [g for g in gold_ids if g not in keep]
            if missing:
                # Drop trailing non-gold entries to make room for truncated-out
                # gold ids, then restore original relative order.
                for elem_id in reversed(list(keep)):
                    if len(keep) + len(missing) <= limit:
                        break
                    if elem_id not in gold_ids:
                        keep.remove(elem_id)
                kept_set = set(keep) | set(missing)
                keep = [elem_id for elem_id in box if elem_id in kept_set]
            box_view = {k: box[k] for k in keep}
        element_list_repr = self._build_element_list_repr(box_view)
        state_prompt = build_omniact_state_prompt(task_desc, element_list_repr)

        # `seq_target` = gold PyAutoGUI script VERBATIM (NOT Element/Action/Value).
        # The OmniACT reward variant parses this directly.
        seq_target = gold_script

        # `operation` carries a structured mirror so the reward never re-reads disk.
        operation = {
            "op": "PYAUTOGUI",          # sentinel; distinguishes from Mind2Web CLICK/SELECT/TYPE
            "script": gold_script,
            "calls": gold_calls,         # parsed [{fn,args_raw,x,y}, ...]
            "boxes": box,                # { elem_id: {top_left, bottom_right} } for coord tolerance
        }

        image_path = str(self._existing_abs(record.get("image", ""), kind="image")) if record.get("image") else ""

        step_payload = {
            "step_index": 0,
            "action_uid": f"{task_uid}_step0",
            "previous_actions": [],          # single-step: no history
            "candidate_ids": [],             # no discrete element ids in OmniACT
            # `tree_repr` is the fixed observation half of the state prompt.
            "tree_repr": element_list_repr,
            "state_prompt": state_prompt,
            "system_prompt": OMNIACT_POLICY_SYSTEM,
            "choices": [],
            "pos_ids": [],
            "operation": operation,
            "target_action": "PYAUTOGUI",
            "seq_target": seq_target,
            # OmniACT has a gold script for every task; valid as long as we parsed >=1 call.
            "valid_positive": len(gold_calls) > 0,
            # OmniACT-specific extras for the reward variant / logging.
            # NOTE: kept under `screenshot_path`, NOT `image_path`, on purpose.
            # OmniACT prompts are text-only (the screenshot is rendered as the
            # element-list text in `tree_repr`; see prompts/omniact.py and
            # limit_images=0 in the config). The rollout treats a step `image_path`
            # as a vLLM image (rollout/trajectory_rollout._multi_modal_data_for_step),
            # so emitting it here would push a screenshot into a text-only request
            # and break generation under limit_images=0. This is provenance only.
            "screenshot_path": image_path,
            "task_description": task_desc,
        }

        gold_trajectory = [
            {
                "step_index": 0,
                "action_uid": step_payload["action_uid"],
                "pos_ids": [],
                "operation": operation,
                "target_action": "PYAUTOGUI",
                "seq_target": seq_target,
                "valid_positive": step_payload["valid_positive"],
            }
        ]

        return {
            # `annotation_id` keeps the Mind2Web field name the rollout reads.
            "annotation_id": task_uid,
            # Best-effort website/domain extracted from the path (web/asics/... or
            # desktop/<os>/<app>/...); purely informational.
            "website": self._infer_app(record.get("task", "")),
            "domain": self._infer_domain(record.get("task", "")),
            "subdomain": None,
            "confirmed_task": task_desc,
            "gold_action_reprs": [seq_target],
            "steps": [step_payload],
            "gold_trajectory": gold_trajectory,
            "system_prompt": OMNIACT_POLICY_SYSTEM,
            # Single-step: gold history reuse is a no-op, but keep the keys the
            # generic rollout expects.
            "previous_action_source": "gold",
            "previous_k": 0,
            # Tag so downstream logging can tell OmniACT rows from Mind2Web rows.
            "benchmark": "omniact",
        }

    @staticmethod
    def _infer_domain(task_path: str) -> Optional[str]:
        # paths look like "data/tasks/web/asics/..." or "data/tasks/desktop/macos/..."
        parts = Path(task_path).parts
        if "tasks" in parts:
            i = parts.index("tasks")
            if i + 1 < len(parts):
                return parts[i + 1]  # "web" | "desktop"
        return None

    @staticmethod
    def _infer_app(task_path: str) -> str:
        # paths look like:
        #   web/<app>/<task_file>            -> app at index 1, file at index 2
        #   desktop/<os>/<app>/<task_file>   -> app at index 2, file at index 3
        # The LAST component is always the task .txt file, so drop it first.
        parts = Path(task_path).parts
        if "tasks" not in parts:
            return "unknown"
        i = parts.index("tasks")
        tail = parts[i + 1 :]          # e.g. ('web','asics','task_1.txt')
        if len(tail) >= 2 and tail[-1].endswith(".txt"):
            tail = tail[:-1]           # drop the task filename -> ('web','asics')
        modality = tail[0] if tail else ""
        if modality == "desktop" and len(tail) >= 3:
            return tail[2]             # desktop/<os>/<app>
        if len(tail) >= 2:
            return tail[1]             # web/<app>  (or desktop/<os> fallback)
        return "unknown"
