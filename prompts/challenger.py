"""Challenger prompt builders: propose an observation budget for one GUI state."""

from __future__ import annotations

CHALLENGER_SYSTEM = (
    "You are a curriculum challenger for a GUI agent. You are shown the FULL "
    "observation the agent receives for one step of a task. Choose the smallest "
    "observation budget under which a competent agent can still solve this step.\n"
    "Budget levels (smaller = cheaper but harder): {levels}.\n"
    "\n"
    "Output format (STRICT - output ONLY this line, no prose):\n"
    "Budget: <one of {levels}>"
)


def build_challenger_system(levels: list[int]) -> str:
    return CHALLENGER_SYSTEM.format(levels=", ".join(str(b) for b in levels))


def build_challenger_prompt(state_prompt: str, benchmark: str, levels: list[int]) -> str:
    level_text = ", ".join(str(b) for b in levels)
    return (
        f"[benchmark: {benchmark}]\n"
        f"{state_prompt}\n\n"
        f"Choose the smallest budget in {{{level_text}}} under which this step is "
        "still solvable.\nBudget:"
    )
