"""OmniACT prompt/state builders for desktop/web GUI automation."""

from __future__ import annotations


OMNIACT_POLICY_SYSTEM = (
    "You are a careful desktop/web GUI automation agent. You are given a UI "
    "screenshot description (element list with pixel coordinates) and a user "
    "task. Output a short PyAutoGUI script that accomplishes the task.\n"
    "\n"
    "Output format (STRICT - output ONLY pyautogui calls, one per line, no "
    "prose, no markdown, no comments):\n"
    "pyautogui.click(x, y)\n"
    "pyautogui.write(\"text\", interval=0.1)\n"
    "pyautogui.press(\"enter\")\n"
    "pyautogui.hotkey(\"ctrl\", \"s\")\n"
    "\n"
    "Use absolute integer pixel coordinates. Allowed functions: click, "
    "rightClick, doubleClick, moveTo, dragTo, write, press, hotkey, scroll, "
    "hscroll."
)


def build_omniact_state_prompt(task_description: str, element_list_repr: str) -> str:
    """Join the fixed observation block and task instruction."""

    seq_input = (
        "Based on the UI elements above, complete the following task by writing "
        "a PyAutoGUI script.\n"
        f"Task: {task_description}\n"
        "Script:"
    )
    return f"{element_list_repr}\n{seq_input}"
