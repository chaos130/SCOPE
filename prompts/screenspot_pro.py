"""ScreenSpot-Pro prompt builders for single-click visual grounding."""

from __future__ import annotations

from typing import Any


SCREENSPOT_PRO_POLICY_SYSTEM = (
    "You are a careful GUI visual-grounding agent. Given a screenshot and a "
    "natural-language instruction, output the single click point that best "
    "matches the target UI element.\n"
    "\n"
    "Output format (STRICT - output ONLY this line, no prose):\n"
    "Click: <x>, <y>\n"
    "\n"
    "Use absolute integer pixel coordinates in the original screenshot."
)


def build_screenspot_pro_prompt(record: dict[str, Any]) -> str:
    """Build the user prompt for one ScreenSpot-Pro example."""

    size = record.get("img_size") or []
    size_text = ""
    if isinstance(size, (list, tuple)) and len(size) >= 2:
        size_text = f"\nImage size: {int(size[0])}x{int(size[1])}."

    app = record.get("application") or "unknown"
    platform = record.get("platform") or "unknown"
    ui_type = record.get("ui_type") or "unknown"
    instruction = record.get("instruction") or ""
    return (
        f"Application: {app} ({platform})\n"
        f"Target type: {ui_type}{size_text}\n"
        f"Instruction: {instruction}\n"
        "Return the click point."
    )
