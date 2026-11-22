"""统一读取 Agent 证据标准和评分标准。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


RUBRIC_ROOT = Path(__file__).resolve().parent

AGENT_RUBRIC_FILES = {
    "professional_identity": "agent1_professional_identity.json",
    "psychological_quality": "agent2_psychological_quality.json",
    "appearance": "agent3_appearance.json",
    "verbal": "agent4_verbal.json",
    "thinking_quality": "agent5_thinking.json",
    "teaching_design": "agent6_design.json",
    "teaching_implementation": "agent7_implementation.json",
    "teaching_evaluation": "agent8_evaluation.json",
}


def load_rubric(name: str) -> dict[str, Any]:
    """按 Agent/维度名称读取 rubric JSON。"""

    try:
        filename = AGENT_RUBRIC_FILES[name]
    except KeyError as error:
        raise KeyError(f"no rubric configured for {name}") from error
    path = RUBRIC_ROOT / filename
    if not path.exists():
        raise FileNotFoundError(f"rubric file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_dimension_scoring(dimension: str) -> dict[str, Any]:
    """返回 Agent1/2/5 使用的评分框架。"""

    payload = load_rubric(dimension)
    if "scoring" in payload:
        return payload["scoring"]
    return payload


def load_text_calibration() -> dict[str, Any]:
    """读取 Agent1/2/5 共用的分数校准规则。"""
    path = RUBRIC_ROOT / "text_dimension_calibration.json"
    return json.loads(path.read_text(encoding="utf-8"))
