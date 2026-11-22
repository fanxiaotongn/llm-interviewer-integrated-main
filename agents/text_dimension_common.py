"""Agent1、Agent2、Agent5 共用的实验评分适配。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents.context import build_text_dimension_context
from agents.deepseek_client import call_json
from config.rubrics.loader import load_dimension_scoring, load_rubric, load_text_calibration
from scoring.teacher_interview_experiment import (
    EVIDENCE_SYSTEM,
    SCORE_SYSTEM,
    aggregate_element_scores,
)


_RUBRICS = {
    dimension: load_rubric(dimension)
    for dimension in ("professional_identity", "psychological_quality", "thinking_quality")
}
SCORING_FRAMEWORK = {
    dimension: load_dimension_scoring(dimension) for dimension in _RUBRICS
}
CALIBRATION = load_text_calibration()
DIMENSION_FOCUS = {
    dimension: rubric.get("evidence_criteria", {}).get("focus", rubric["scoring"].get("label", dimension))
    for dimension, rubric in _RUBRICS.items()
}
DIMENSION_STAGES = {
    dimension: tuple(rubric.get("evidence_criteria", {}).get("stages", ()))
    for dimension, rubric in _RUBRICS.items()
}


def build_evidence_prompt(dimension: str, facts: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    full_context = build_text_dimension_context(facts)
    selected_stages = DIMENSION_STAGES[dimension]
    candidate = full_context.get("candidate", {})
    candidate = {
        "candidate_id": candidate.get("candidate_id"),
        "question": candidate.get("question", ""),
    }
    all_measurements = full_context.get("measurements", {})
    measurements: dict[str, Any] = {}
    if dimension == "psychological_quality":
        measurements = {
            "speech": all_measurements.get("speech", {}),
            "audio": all_measurements.get("audio", {}),
            "psychological_assistive": all_measurements.get(
                "psychological_assistive", {}
            ),
        }
    elif dimension == "thinking_quality":
        measurements = {
            "speech": all_measurements.get("speech", {}),
            "teaching": all_measurements.get("teaching", {}),
        }
    context: dict[str, Any] = {
        "candidate": candidate,
        "stages": full_context.get("stages", {}),
        "by_stage": {
            stage: full_context.get("by_stage", {}).get(stage, [])
            for stage in selected_stages
        },
        "measurements": measurements,
    }
    if dimension == "thinking_quality":
        context["events"] = {
            "items": [
                {
                    key: event.get(key)
                    for key in ("event_id", "unit_id", "type", "title", "start", "end")
                    if key in event
                }
                for event in facts.get("events", {}).get("items", [])
            ]
        }
    framework = SCORING_FRAMEWORK[dimension]
    payload = {
        "dimension": dimension,
        "official_framework": framework,
        "evaluation_focus": DIMENSION_FOCUS[dimension],
        "context": context,
        "requested_output": {
            "dimension": dimension,
            "positive_evidence": [
                {"stage": "structured_qa", "start": 0, "end": 0, "quote": "", "interpretation": ""}
            ],
            "negative_or_limiting_evidence": [
                {"stage": "structured_qa", "start": 0, "end": 0, "quote": "", "interpretation": ""}
            ],
            "cross_stage_observations": [],
            "evidence_limitations": [],
        },
    }
    user = f"""请提取与“{framework.get('label', dimension)}”有关的事实证据，不评分、不定档。

评价重点：{DIMENSION_FOCUS[dimension]}

要求：
- 只引用 context.by_stage 中已经出现的候选人原文，quote 必须逐字可核查。
- 不要把考官提问、流程指令或试讲中的非候选人话语当成证据。
- 没有角色信息或无法确认说话人时，标记证据边界，不要猜测。
- 停顿、填充词、音频指标只能辅助，不能单独证明人格或能力。
- 不要使用固定关键词计分；本阶段只找证据。

输入与输出要求：
{json.dumps(payload, ensure_ascii=False, indent=2)}

只输出合法JSON。"""
    return user, context


def extract_dimension(
    dimension: str, facts: dict[str, Any], env_file: Path | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    user, context = build_evidence_prompt(dimension, facts)
    result, usage = call_json(EVIDENCE_SYSTEM, user, env_file)
    result["dimension"] = dimension
    # 供同一 Agent 的评分阶段使用，不写入给模型的最终证据文本。
    result["_scoring_context"] = context
    return result, usage


def score_dimension(
    dimension: str, evidence: dict[str, Any], env_file: Path | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    framework = SCORING_FRAMEWORK[dimension]
    scoring_payload = {
        "dimension": dimension,
        "official_framework": framework,
        "mid_band_calibration_guide": CALIBRATION["mid_band_guide"] if dimension != "thinking_quality" else None,
        "dimension_specific_scoring_calibration": CALIBRATION["dimensions"][dimension],
        "evaluation_focus": DIMENSION_FOCUS[dimension],
        "local_features": evidence.get("_scoring_context", {}).get("measurements", {}),
        "extracted_evidence": {
            key: value for key, value in evidence.items() if not key.startswith("_")
        },
        "requested_output": {
            "element_scores": [
                {
                    "element": element,
                    "score": 0.0,
                    "max_score": framework.get("element_max_scores", {}).get(element, 5.0),
                    "level": "优/中/差",
                    "confidence": "高/中/低",
                    "reason": "",
                    "evidence": [],
                }
                for element in framework["elements"]
            ],
            "overall_score": 0.0,
            "overall_observation": "",
            "limitation": "",
            "improvement": "",
        },
    }
    user = f"""请先分别判断每个官方测评要素的证据覆盖和限制，再给出各要素分数。

评分维度：{DIMENSION_FOCUS[dimension]}
评分标准：
{json.dumps(framework, ensure_ascii=False, indent=2)}

输入证据：
{json.dumps(scoring_payload, ensure_ascii=False, indent=2)}

评分要求：
- 不把缺少证据直接当成负面表现，应降低置信度并说明边界。
- 只能引用输入中已有且可核查的证据。
- 音频和心理辅助指标不能替代语义证据，也不能使用本地参考分。
- 只输出合法JSON，不输出Markdown。"""
    result, usage = call_json(SCORE_SYSTEM, user, env_file)
    result["dimension"] = dimension
    result["evidence_review"] = {
        key: value for key, value in evidence.items() if not key.startswith("_")
    }
    result = aggregate_element_scores(dimension, result)
    result["max_score"] = float(framework.get("max_score", 5.0))
    return result, usage
