"""Agent1：职业认知。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agents.text_dimension_common import extract_dimension, score_dimension


DIMENSION = "professional_identity"


def extract(facts: dict[str, Any] | Path, env_file: Path | None = None):
    if isinstance(facts, Path):
        import json
        facts = json.loads(facts.read_text(encoding="utf-8"))
    return extract_dimension(DIMENSION, facts, env_file)


def score(evidence: dict[str, Any], env_file: Path | None = None):
    return score_dimension(DIMENSION, evidence, env_file)
