"""文件数据集工作流运行入口。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from scoring.report_builder import build_report
from workflow.graph import EvaluationWorkflow, EvaluationState, empty_evaluation

__all__ = ["EvaluationWorkflow", "EvaluationState", "empty_evaluation"]


def run_candidate_workflow(
    candidate_id: str,
    facts: dict[str, Any],
    env_file: Path,
    *,
    score_teaching: bool,
    score_multimodal: bool,
    score_design: bool = False,
    score_text_dimensions: bool = False,
    extract_teaching: bool = False,
    extract_multimodal: bool = False,
    evaluate_chief: bool = False,
) -> dict[str, Any]:
    """运行八维评分、红线检测与总考官工作流并整理为 evaluation.json 契约。"""
    raw = asyncio.run(
        EvaluationWorkflow().run_candidate(
            candidate_id,
            facts,
            env_file,
            score_teaching=score_teaching,
            score_multimodal=score_multimodal,
            score_design=score_design,
            score_text_dimensions=score_text_dimensions,
            extract_teaching=extract_teaching,
            extract_multimodal=extract_multimodal,
            evaluate_chief=evaluate_chief,
        )
    )
    return build_report(
        candidate_id, raw["modules"], facts=facts, metadata=raw.get("metadata"),
    )

