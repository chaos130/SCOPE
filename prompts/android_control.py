"""AndroidControl prompt/state builders for offline trajectory rollout."""

from __future__ import annotations

from typing import Any, Optional

AC_POLICY_SYSTEM = (
    "You are a careful mobile-app navigation agent. Given an Android screen's "
    "accessibility-tree element list and a user task, decide the next action.\n"
    "\n"
    "Your output must be no more than 30 tokens.\n"
    "\n"
    "Output format (STRICT — output ONLY this, no extra text, no thoughts):\n"
    "Element: (<class> id=<N> <short description copied from the list>)\n"
    "Action: CLICK | LONG_PRESS | TYPE\n"
    "Value: <text to type for TYPE; omit the Value line for CLICK/LONG_PRESS>\n"
    "\n"
    "If the target is not in the element list, use Element: None with one of "
    "CLICK, LONG_PRESS, TYPE, OPEN_APP, SCROLL, NAVIGATE_HOME, NAVIGATE_BACK, "
    "WAIT, STATUS. Then Value carries the parameter: 'x,y' coordinates for "
    "CLICK/LONG_PRESS, the text for TYPE, the app name for OPEN_APP, the "
    "direction for SCROLL, the goal status for STATUS; omit Value for "
    "NAVIGATE_HOME/NAVIGATE_BACK/WAIT.\n"
    "\n"
    "If no valid action is appropriate:\n"
    "Element: None\n"
    "Action: NONE\n"
)

# Map AndroidControl element-grounded action_type -> Element/Action/Value verb.
# LONG_PRESS keeps the official verb so a gold echo satisfies the official
# verb-equivalence classes — SELECT does not.
_ACTION_VERB = {"click": "CLICK", "type": "TYPE", "long_press": "LONG_PRESS"}


def _to_int(v: Any, default: int = 0) -> int:
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return default


def _bounds(node: dict[str, Any]) -> Optional[tuple[int, int, int, int]]:
    """Return (left, top, right, bottom) from a node's bounds, or None.

    # ASSUMPTION: bounds live under 'bounds_in_screen' as either
    #   {'left','top','right','bottom'}  OR  [left, top, right, bottom].
    # The parsed HF mirror uses the dict form (left/right/top/bottom per the
    # README element schema). Verify the exact key spelling.
    """
    b = node.get("bounds_in_screen", node.get("bounds"))
    if b is None:
        return None
    if isinstance(b, dict):
        return (
            _to_int(b.get("left")),
            _to_int(b.get("top")),
            _to_int(b.get("right")),
            _to_int(b.get("bottom")),
        )
    if isinstance(b, (list, tuple)) and len(b) == 4:
        return (_to_int(b[0]), _to_int(b[1]), _to_int(b[2]), _to_int(b[3]))
    return None


def _point_in_bounds(x: int, y: int, bounds: tuple[int, int, int, int]) -> bool:
    left, top, right, bottom = bounds
    return left <= x <= right and top <= y <= bottom


def _node_desc(node: dict[str, Any]) -> str:
    """Short human description of an a11y node for the element list line.

    # ASSUMPTION: descriptive text is in 'text' / 'content_description';
    # class in 'class_name'; resource id in 'view_id_resource_name'.
    """
    text = (node.get("text") or "").strip()
    desc = (node.get("content_description") or "").strip()
    rid = (node.get("view_id_resource_name") or "").strip()
    label = text or desc or rid or ""
    label = " ".join(label.split())[:60]
    return label


def _node_class(node: dict[str, Any]) -> str:
    cls = (node.get("class_name") or "").strip()
    # Keep only the leaf class name (android.widget.Button -> Button).
    return cls.split(".")[-1] if cls else "View"


def _flatten_tree(tree_obj: Any) -> list[dict[str, Any]]:
    """Flatten the a11y forest into a list of element nodes.

    Handles the three shapes the mirrors produce:
      * already a flat list[dict]  (parsed mirror, common)
      * {'tree': [...]} or list of windows each with a 'tree' list
      * nested by 'child_ids' (we just take all nodes regardless of nesting)
    # ASSUMPTION: confirm which shape your download yields via --inspect.
    """
    if tree_obj is None:
        return []
    nodes: list[dict[str, Any]] = []

    def _collect(obj: Any) -> None:
        if isinstance(obj, dict):
            if "tree" in obj and isinstance(obj["tree"], (list, tuple)):
                for n in obj["tree"]:
                    _collect(n)
            elif "action_type" not in obj and ("class_name" in obj or "bounds_in_screen" in obj or "bounds" in obj):
                nodes.append(obj)
            else:
                # window wrapper or unknown dict; descend into list-valued fields
                for v in obj.values():
                    if isinstance(v, (list, tuple)):
                        _collect(v)
        elif isinstance(obj, (list, tuple)):
            for n in obj:
                _collect(n)

    _collect(tree_obj)
    return nodes


def _is_interactable(node: dict[str, Any], include_invisible: bool) -> bool:
    """Keep nodes worth showing the policy (clickable / has text / visible)."""
    if not include_invisible and node.get("is_visible_to_user") is False:
        return False
    # Prefer nodes that are enabled and have either a label or available actions.
    if node.get("is_enabled") is False:
        return False
    has_label = bool(_node_desc(node))
    has_actions = bool(node.get("actions"))
    return has_label or has_actions


def build_ac_seq_input(
    goal: str,
    instruction: str,
    previous_actions: list[str],
    previous_k: int = 5,
) -> str:
    """Task/history block appended after the element list (mirrors Mind2Web)."""
    seq_input = (
        "Based on the mobile screen accessibility tree above, complete the task.\n"
        f"Goal: {goal}\n"
        f"Current step instruction: {instruction}\n"
        "Previous actions:\n"
    )
    if previous_actions:
        for action in previous_actions[-previous_k:]:
            seq_input += f"{action}\n"
    else:
        seq_input += "None\n"
    seq_input += "What should be the next action?"
    return seq_input


def build_ac_tree_state(
    tree_obj: Any,
    max_elements: int = 60,
    include_invisible: bool = False,
) -> tuple[str, list[list[Any]], list[str], list[dict[str, Any]]]:
    """Render the a11y tree into an id-annotated element list.

    Returns:
        tree_repr: the multi-line element-list text (first half of state S).
        choices: [[id_str, short_repr], ...] in rendered order.
        candidate_ids: list of id strings ("0".."N-1").
        rendered_nodes: the actual node dicts (with bounds) in id order, so the
            caller can match the gold (x,y) to an id by bbox containment.
    """
    nodes = [n for n in _flatten_tree(tree_obj) if _is_interactable(n, include_invisible)]
    nodes = nodes[:max_elements]

    lines: list[str] = []
    choices: list[list[Any]] = []
    candidate_ids: list[str] = []
    for idx, node in enumerate(nodes):
        cls = _node_class(node)
        desc = _node_desc(node)
        line = f"(<{cls}> id={idx} {desc})".rstrip()
        lines.append(line)
        choices.append([str(idx), line])
        candidate_ids.append(str(idx))

    tree_repr = "\n".join(lines) if lines else "(no interactable elements)"
    return tree_repr, choices, candidate_ids, nodes


def _match_element_id(
    action: dict[str, Any],
    rendered_nodes: list[dict[str, Any]],
) -> tuple[Optional[int], Optional[dict[str, Any]]]:
    """Find the rendered element whose bbox contains the action's (x,y).

    Returns (id, node) or (None, None). Uses the paper's bbox-containment rule;
    if several boxes contain the point, the SMALLEST-area box wins (tightest
    enclosing element, standard a11y disambiguation).
    """
    x, y = action.get("x"), action.get("y")
    if x is None or y is None:
        return None, None
    xi, yi = _to_int(x), _to_int(y)
    best_id: Optional[int] = None
    best_node: Optional[dict[str, Any]] = None
    best_area = None
    for idx, node in enumerate(rendered_nodes):
        b = _bounds(node)
        if b and _point_in_bounds(xi, yi, b):
            area = max(0, (b[2] - b[0])) * max(0, (b[3] - b[1]))
            if best_area is None or area < best_area:
                best_area, best_id, best_node = area, idx, node
    return best_id, best_node


def _screen_wh(tree_obj: Any, rendered_nodes: list[dict[str, Any]]) -> tuple[int, int]:
    """Best-effort screen (width,height) for coordinate-tolerance rewards.

    # ASSUMPTION: not always present in the a11y tree. We take the max right/
    # bottom over rendered node bounds as a proxy if explicit screenshot_width/
    # height are not threaded in. Verify against screenshot_widths/heights.
    """
    max_r, max_b = 0, 0
    for node in rendered_nodes:
        b = _bounds(node)
        if b:
            max_r = max(max_r, b[2])
            max_b = max(max_b, b[3])
    return (max_r or 1080, max_b or 2400)  # common Android default fallback


def build_ac_seq_target(
    action: dict[str, Any],
    element_id: Optional[int],
    choices: list[list[Any]],
) -> str:
    """Build the GOLD Element/Action/Value target string.

    Element-grounded (click/type/long_press resolved to an id) -> full schema,
    scored by the EXISTING Mind2Web reward unchanged.
    Everything else -> 'None' (the generic reward's NONE gold). The reward
    VARIANT (rewards/android_control.py) overrides the answer head for those.
    """
    at = action.get("action_type", "unknown")
    verb = _ACTION_VERB.get(at)
    if verb is None or element_id is None:
        if at == "open_app":
            return f"Element: None\nAction: OPEN_APP\nValue: {action.get('app_name', '')}"
        if at == "scroll":
            return f"Element: None\nAction: SCROLL\nValue: {action.get('direction', '')}"
        if at in {"navigate_home", "navigate_back", "wait"}:
            return f"Element: None\nAction: {at.upper()}"
        if at == "status":
            return f"Element: None\nAction: STATUS\nValue: {action.get('goal_status', '')}"
        if at == "type":
            # DECISION AC-4: typed text needs no coordinates; Value is the text only.
            return f"Element: None\nAction: TYPE\nValue: {action.get('text', '')}"
        if at in {"click", "long_press"}:
            return f"Element: None\nAction: {at.upper()}\nValue: {action.get('x')},{action.get('y')}"
        return "Element: None\nAction: NONE"

    short_repr = choices[element_id][1] if 0 <= element_id < len(choices) else f"(id={element_id})"
    seq = f"Element: {short_repr}\n"
    seq += f"Action: {verb}\n"
    if verb == "TYPE":
        seq += f"Value: {action.get('text', '')}"
    return seq


def build_step_prompt(tree_repr: str, seq_input: str) -> str:
    """Join the two AndroidControl state components into policy prompt S.

    Same signature/semantics as prompts.mind2web.build_step_prompt so the
    generic rollout's policy-mode rebuild path works without modification.
    """
    return f"{tree_repr}\n{seq_input}"


def build_ac_step_state(
    tree_obj: Any,
    goal: str,
    instruction: str,
    previous_actions: list[str],
    action: dict[str, Any],
    previous_k: int = 5,
    max_elements: int = 60,
    include_invisible: bool = False,
) -> dict[str, Any]:
    """Build the complete fixed state record for one AndroidControl step.

    Returns the fields the adapter copies into ``step_payload`` (matching the
    Mind2Web ``build_step_state`` return contract) plus AndroidControl extras.
    """
    tree_repr, choices, candidate_ids, rendered_nodes = build_ac_tree_state(
        tree_obj, max_elements=max_elements, include_invisible=include_invisible
    )
    seq_input = build_ac_seq_input(goal, instruction, previous_actions, previous_k=previous_k)
    state_prompt = build_step_prompt(tree_repr, seq_input)

    element_id, element_node = _match_element_id(action, rendered_nodes)
    is_grounded = (
        action.get("action_type") in _ACTION_VERB and element_id is not None
    )
    pos_ids = [str(element_id)] if is_grounded else []
    seq_target = build_ac_seq_target(action, element_id if is_grounded else None, choices)

    # `operation` mirrors Mind2Web's {op, value} so any code reading it stays happy.
    op = _ACTION_VERB.get(action.get("action_type"), "NONE") if is_grounded else "NONE"
    operation = {"op": op, "value": action.get("text", "") if op == "TYPE" else ""}

    target_element = None
    if element_node is not None:
        target_element = {
            "id": element_id,
            "bbox": _bounds(element_node),
            "class": _node_class(element_node),
            "desc": _node_desc(element_node),
        }

    return {
        "tree_repr": tree_repr,
        "seq_input": seq_input,
        "state_prompt": state_prompt,
        "system_prompt": AC_POLICY_SYSTEM,
        "choices": choices,
        "candidate_ids": candidate_ids,
        "pos_ids": pos_ids,
        "operation": operation,
        "seq_target": seq_target,
        # AndroidControl extras consumed by the reward variant:
        "is_grounded": bool(is_grounded),
        "target_element": target_element,
        # Per-candidate bboxes (id order) so the reward can resolve a predicted
        # `Element: id=N` to that element's center for the official point rule.
        "candidate_bboxes": [_bounds(n) for n in rendered_nodes],
        "screen_wh": _screen_wh(tree_obj, rendered_nodes),
    }
