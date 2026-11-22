"""Whitelist task data; examiner scores and annotations never enter agent prompts."""

from copy import deepcopy
from typing import Any


def question_fields(source: Any) -> dict[str, Any]:
    if not isinstance(source, dict):
        return {}
    result = {key: source[key] for key in (
        "title", "text", "subject", "grade", "chapter",
    ) if isinstance(source.get(key), str)}
    if isinstance(source.get("requirements"), list):
        # Preserve invalid input for explicit validation, rather than silently dropping it.
        result["requirements"] = deepcopy(source["requirements"])
    sidebar = source.get("sidebar")
    if isinstance(sidebar, dict):
        result["sidebar"] = {key: sidebar[key] for key in ("title", "text")
                             if isinstance(sidebar.get(key), str)}
    return result
