"""评分结果的纯程序处理，不负责调用模型。"""

from __future__ import annotations

from typing import Any

from workflow.state import AgentResult, ReferenceScores


def summarize_results(results: dict[str, AgentResult]) -> dict[str, Any]:
    scores = {
        name: result.score
        for name, result in results.items()
        if result.score is not None
    }
    return {"scores": scores, "score_count": len(scores)}


def compare_with_reference(
    predicted: dict[str, float], reference: ReferenceScores
) -> dict[str, Any]:
    differences = {
        key: value - reference.dimensions[key]
        for key, value in predicted.items()
        if key in reference.dimensions
    }
    return {
        "predicted": predicted,
        "reference": reference.dimensions,
        "differences": differences,
        "reference_total": reference.total,
    }
