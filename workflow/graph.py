"""基于 LangGraph 的考生评估工作流。"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph


def _merge_dicts(
    left: dict[str, Any] | None, right: dict[str, Any] | None
) -> dict[str, Any]:
    """递归合并并行节点的字典输出。"""

    merged = dict(left or {})
    for key, value in (right or {}).items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


class EvaluationState(TypedDict, total=False):
    """所有节点共享的统一状态。

    输入、证据、Agent 输出、评分和流程元数据集中在一个状态中。
    字典字段使用 reducer，支持评分 Agent 并行写入各自结果。
    """

    candidate_id: str
    facts: dict[str, Any]
    env_file: Optional[Path]
    options: dict[str, Any]
    evidence: Annotated[dict[str, Any], _merge_dicts]
    agent_outputs: Annotated[dict[str, Any], _merge_dicts]
    scores: Annotated[dict[str, Any], _merge_dicts]
    errors: Annotated[dict[str, Any], _merge_dicts]
    metadata: Annotated[dict[str, Any], _merge_dicts]
    status: str


def _record_agent_result(
    module_name: str,
    result: dict[str, Any],
    usage: dict[str, Any],
) -> dict[str, Any]:
    """将一个 Agent 的结果写入统一状态。"""

    evidence = result.get("evidence")
    score_details = result.get("score_details")
    output = dict(result)
    output["usage"] = usage
    update: dict[str, Any] = {
        "agent_outputs": {module_name: output},
        "metadata": {"usage": {module_name: usage}},
    }
    if evidence is not None:
        update["evidence"] = {module_name: evidence}
    if score_details is not None:
        update["scores"] = {module_name: score_details}
    return update


def _enabled(state: EvaluationState, module_name: str) -> bool:
    enabled = state.get("options", {}).get("enabled_agents")
    return enabled is None or module_name in enabled


def _skipped_result(module_name: str) -> dict[str, Any]:
    return {"agent_outputs": {module_name: {"status": "skipped"}}}


def _agent_error(
    module_name: str,
    error: Exception,
    *,
    stage: str,
    evidence: Any = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message = f"{type(error).__name__}: {str(error)[:800]}"
    result: dict[str, Any] = {
        "status": "error",
        "score_details": {"status": "error", "score": None, "reason": f"{stage}失败：{message}"},
    }
    if evidence is not None:
        result["evidence"] = evidence
    return _record_agent_result(
        module_name, result,
        {**(usage or {}), stage: {"status": "error", "error": message}},
    )


def _enabled_modules(
    *,
    score_teaching: bool,
    score_multimodal: bool,
    score_design: bool,
    score_text_dimensions: bool,
    evaluate_chief: bool = False,
    extract_teaching: bool = False,
    extract_multimodal: bool = False,
) -> list[str]:
    enabled: list[str] = []
    if score_multimodal or extract_multimodal:
        enabled.extend(("appearance", "verbal"))
    if score_teaching or extract_teaching:
        enabled.extend(("teaching_implementation", "teaching_evaluation"))
    if score_design:
        enabled.append("teaching_design")
    if score_text_dimensions:
        enabled.extend(("professional_identity", "psychological_quality", "thinking"))
    if enabled:
        enabled.append("redline_detection")
        enabled.append("chief_examiner")
    return enabled


def _speaker_role_node(state: EvaluationState) -> dict[str, Any]:
    """只调用一次角色识别，为 Agent1/2/5 提供候选人证据边界。"""

    if not any(
        _enabled(state, name)
        for name in ("professional_identity", "psychological_quality", "thinking", "redline_detection")
    ):
        return {"metadata": {"speaker_role_identification": {"status": "skipped"}}}

    from agents.context import facts_to_interview_segments
    from agents.deepseek_client import load_env
    from scoring.teacher_interview_experiment import Segment, infer_speaker_roles

    facts = state["facts"]
    items = facts_to_interview_segments(facts)
    if not items:
        return {"metadata": {"speaker_role_identification": {"available": False, "reason": "无可用转写片段"}}}

    if all(item.get("role") in {"candidate", "interviewer"} for item in items):
        return {
            "metadata": {
                "speaker_role_identification": {
                    "available": True,
                    "source": "facts",
                    "model_calls": 0,
                }
            }
        }

    load_env(state.get("env_file"))
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    if not api_key:
        return {
            "metadata": {
                "speaker_role_identification": {
                    "available": False,
                    "reason": "DEEPSEEK_API_KEY 未配置，保留原始 speaker 字段",
                }
            }
        }

    segments = [
        Segment(
            start=item["start"],
            end=item["end"],
            text=item["text"],
            speaker=item.get("speaker"),
            role=None,
        )
        for item in items
    ]
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    try:
        role_result = infer_speaker_roles(segments, api_key, base_url, model)
    except Exception as error:
        return {
            "metadata": {
                "speaker_role_identification": {
                    "available": False,
                    "reason": str(error),
                    "model_calls": 1,
                }
            }
        }

    enriched = copy.deepcopy(facts)
    by_index = {
        item.get("index"): item
        for item in enriched.get("transcript", {}).get("items", [])
    }
    for source, segment in zip(items, segments):
        target = by_index.get(source.get("index"))
        if target is not None and segment.role:
            target["role"] = segment.role
    # 心理音频报告在预处理阶段生成，此时尚无角色标签；角色识别完成后
    # 立即用带标签的 facts 重算，避免把可读音频误报为不可用。
    try:
        from preprocessing.psych_audio import rebuild_psych_audio_from_facts

        report_path = Path(str(enriched.get("_asset_root", ""))) / "processed" / "psych_quality_report.json"
        if report_path.parent.exists():
            psych_summary, _ = rebuild_psych_audio_from_facts(enriched, report_path)
            measurements = enriched.setdefault("measurements", {})
            measurements["audio"] = {
                "status": "waveform_derived" if psych_summary.get("audio_available") else "unavailable",
                "scope": "whole_interview_and_stage_level",
                "psych_quality": psych_summary,
            }
            measurements["psychological_assistive"] = psych_summary
    except Exception:
        # 角色识别成功时仍保留主流程结果；音频重算失败由原报告说明。
        pass
    enriched.setdefault("metadata", {})["speaker_role_identification"] = {
        "available": True,
        "source": "deepseek",
        "model": model,
        "model_calls": 1,
        "candidate_segment_count": role_result.get("candidate_segment_count"),
        "interviewer_segment_count": role_result.get("interviewer_segment_count"),
        "confidence": role_result.get("confidence"),
    }
    return {
        "facts": enriched,
        "metadata": {
            "speaker_role_identification": enriched["metadata"]["speaker_role_identification"]
        },
    }


def _appearance_node(state: EvaluationState) -> dict[str, Any]:
    if not _enabled(state, "appearance"):
        return _skipped_result("appearance")
    from agents.agent3_appearance import extract, score

    try:
        evidence, usage = extract(state["facts"], state.get("env_file"))
        result: dict[str, Any] = {"status": "evidence_extracted", "evidence": evidence}
        if state.get("options", {}).get("score_multimodal", False):
            scored, score_usage = score(evidence, state.get("env_file"))
            result.update({"status": scored.get("status", "scored"), "score_details": scored})
            usage = {"extract": usage, "score": score_usage}
        return _record_agent_result("appearance", result, usage)
    except Exception as error:
        return _agent_error("appearance", error, stage="观察或评分", usage={"calls": 1})


def _verbal_node(state: EvaluationState) -> dict[str, Any]:
    if not _enabled(state, "verbal"):
        return _skipped_result("verbal")
    from agents.agent4_verbal import extract, score

    try:
        evidence, usage = extract(state["facts"], state.get("env_file"))
        result: dict[str, Any] = {"status": "evidence_extracted", "evidence": evidence}
        if state.get("options", {}).get("score_multimodal", False):
            scored, score_usage = score(evidence, state.get("env_file"))
            result.update({"status": scored.get("status", "scored"), "score_details": scored})
            usage = {"extract": usage, "score": score_usage}
        return _record_agent_result("verbal", result, usage)
    except Exception as error:
        return _agent_error("verbal", error, stage="观察或评分", usage={"calls": 1})


def _implementation_node(state: EvaluationState) -> dict[str, Any]:
    if not _enabled(state, "teaching_implementation"):
        return _skipped_result("teaching_implementation")
    from agents.agent7_implementation import evaluate, extract

    try:
        if state.get("options", {}).get("score_teaching", False):
            result, usage = evaluate(state["facts"], state.get("env_file"))
        else:
            evidence, usage = extract(state["facts"], state.get("env_file"))
            result = {"status": "evidence_extracted", "evidence": evidence}
        return _record_agent_result("teaching_implementation", result, usage)
    except Exception as error:
        return _agent_error("teaching_implementation", error, stage="七分项评估",
                            evidence={}, usage={"status": "error"})


def _design_node(state: EvaluationState) -> dict[str, Any]:
    if not _enabled(state, "teaching_design"):
        return _skipped_result("teaching_design")
    from agents.agent6_design import extract, score

    try:
        evidence, usage = extract(state["facts"], state.get("env_file"))
        result: dict[str, Any] = {"status": "evidence_extracted", "evidence": evidence}
        if state.get("options", {}).get("score_design", False):
            scored, score_usage = score(evidence, state.get("env_file"))
            result.update({"status": scored.get("status", "scored"), "score_details": scored})
            usage = {"extract": usage, "score": score_usage}
        return _record_agent_result("teaching_design", result, usage)
    except Exception as error:
        return _agent_error("teaching_design", error, stage="教案观察或评分",
                            evidence={"evidence_items": []}, usage={"calls": 1})


def _text_dimension_node(
    state: EvaluationState, module_name: str, dimension: str
) -> dict[str, Any]:
    if not _enabled(state, module_name):
        return _skipped_result(module_name)
    from agents.text_dimension_common import extract_dimension, score_dimension

    try:
        evidence, usage = extract_dimension(dimension, state["facts"], state.get("env_file"))
        result: dict[str, Any] = {"status": "evidence_extracted", "evidence": evidence}
        if state.get("options", {}).get("score_text_dimensions", False):
            scored, score_usage = score_dimension(dimension, evidence, state.get("env_file"))
            result.update({"status": "scored", "score_details": scored})
            usage = {"extract": usage, "score": score_usage}
        return _record_agent_result(module_name, result, usage)
    except Exception as error:
        return _agent_error(module_name, error, stage="证据提取或评分", usage={"calls": 1})


def _professional_identity_node(state: EvaluationState) -> dict[str, Any]:
    return _text_dimension_node(state, "professional_identity", "professional_identity")


def _psychological_quality_node(state: EvaluationState) -> dict[str, Any]:
    return _text_dimension_node(state, "psychological_quality", "psychological_quality")


def _thinking_node(state: EvaluationState) -> dict[str, Any]:
    return _text_dimension_node(state, "thinking", "thinking_quality")


def _evaluation_node(state: EvaluationState) -> dict[str, Any]:
    if not _enabled(state, "teaching_evaluation"):
        return _skipped_result("teaching_evaluation")
    from agents.agent8_evaluation import evaluate, extract

    try:
        if state.get("options", {}).get("score_teaching", False):
            scored, usage = evaluate(state["facts"], state.get("env_file"))
            result = {"status": "scored", "score_details": scored}
        else:
            evidence, usage = extract(state["facts"], state.get("env_file"))
            result = {"status": "evidence_extracted", "evidence": evidence}
        return _record_agent_result("teaching_evaluation", result, usage)
    except Exception as error:
        return _agent_error("teaching_evaluation", error, stage="证据提取或评分",
                            evidence={"process_evaluation": [], "effect_evaluation": []},
                            usage={"calls": 1})


def _redline_scan_node(state: EvaluationState) -> dict[str, Any]:
    if not _enabled(state, "redline_detection"):
        return _skipped_result("redline_detection")
    from agents.redline_detection import scan_candidate_material

    try:
        review, usage = scan_candidate_material(
            state["facts"], state.get("env_file"), agent_outputs=state.get("agent_outputs", {}),
        )
        return _record_agent_result("redline_detection", {
            "status": review["status"], "risk_review": review, "evidence": review,
        }, {"text_and_lesson_plan": usage})
    except Exception as error:
        review = {"status": "incomplete", "findings": [],
                  "limitations": [f"政治性专项筛查失败：{type(error).__name__}: {str(error)[:500]}"]}
        return _record_agent_result("redline_detection", {
            "status": "incomplete", "risk_review": review, "evidence": review,
        }, {"text_and_lesson_plan": {"status": "error", "error": str(error)[:500]}})


def _redline_finalize_node(state: EvaluationState) -> dict[str, Any]:
    if not _enabled(state, "redline_detection"):
        return _skipped_result("redline_detection")
    from agents.redline_detection import combine_reviews, scan_board_observations

    modules = state.get("agent_outputs", {})
    redline = modules.get("redline_detection", {})
    text_review = redline.get("risk_review", {
        "status": "incomplete", "findings": [], "limitations": ["政治性专项筛查没有结果"],
    })
    implementation = modules.get("teaching_implementation", {})
    details = implementation.get("score_details", {})
    stages = details.get("stages", {}) if isinstance(details, dict) else {}
    board_stage = stages.get("board", {}) if isinstance(stages, dict) else {}
    usage = dict(redline.get("usage", {}))

    if isinstance(board_stage, dict) and board_stage:
        try:
            board_review, board_usage = scan_board_observations(
                board_stage.get("observations", []), state.get("env_file"),
                content_level=board_stage.get("content_level"),
            )
            usage["board"] = board_usage
        except Exception as error:
            board_review = {"status": "incomplete", "findings": [],
                            "limitations": [f"板书政治性专项筛查失败：{type(error).__name__}: {str(error)[:500]}"]}
            usage["board"] = {"status": "error", "error": str(error)[:500]}
    else:
        board_review = {"status": "incomplete", "findings": [],
                        "limitations": ["Agent7没有提供可复用的板书观察结果"]}

    review = combine_reviews(text_review, board_review)
    return _record_agent_result("redline_detection", {
        "status": review["status"], "risk_review": review, "evidence": review,
    }, usage)


async def _chief_examiner_node(state: EvaluationState) -> dict[str, Any]:
    legacy_alias = "arbitration" in (state.get("options", {}).get("enabled_agents") or [])
    if not _enabled(state, "chief_examiner") and not legacy_alias:
        return _skipped_result("chief_examiner")
    from agents.chief_examiner import POLICY, evaluate_chief

    try:
        result, scores, usage = await evaluate_chief(
            state.get("agent_outputs", {}), state["facts"], state.get("env_file"),
        )
    except Exception as error:
        result = {
            "status": "incomplete", "summary": "总考官初审或结果校验失败，转人工复核。",
            "human_review_required": True, "score_policy": POLICY,
            "limitations": [f"{type(error).__name__}: {str(error)[:500]}"],
        }
        scores, usage = {}, {"status": "error"}
    update = _record_agent_result("chief_examiner", {
        "status": result["status"], "review": result, "final_assessments": scores, "evidence": result,
    }, usage)
    redline_output = state.get("agent_outputs", {}).get("redline_detection")
    if isinstance(redline_output, dict):
        from agents.redline_detection import apply_chief_feedback

        redline_review = redline_output.get("risk_review")
        updated_redline_review = apply_chief_feedback(redline_review, result)
        if updated_redline_review is not redline_review:
            update["agent_outputs"]["redline_detection"] = {
                **redline_output,
                "status": updated_redline_review.get("status", redline_output.get("status")),
                "risk_review": updated_redline_review,
                "evidence": updated_redline_review,
            }
    if legacy_alias:
        update["agent_outputs"]["arbitration"] = {
            "status": result["status"], "arbitration": result, "usage": usage,
        }
    return update


class EvaluationWorkflow:
    """八维评分、红线检测和总考官复核的 LangGraph 工作流。"""

    def __init__(self, llm_client: Any = None):
        self.llm_client = llm_client
        self.graph = self._build_graph()

    @staticmethod
    def _build_graph():
        builder = StateGraph(EvaluationState)
        builder.add_node("agent3_appearance", _appearance_node)
        builder.add_node("agent4_verbal", _verbal_node)
        builder.add_node("agent7_implementation", _implementation_node)
        builder.add_node("agent8_evaluation", _evaluation_node)
        builder.add_node("agent6_design", _design_node)
        builder.add_node("agent1_professional_identity", _professional_identity_node)
        builder.add_node("agent2_psychological_quality", _psychological_quality_node)
        builder.add_node("agent5_thinking", _thinking_node)
        builder.add_node("agent9_chief_examiner", _chief_examiner_node)
        builder.add_node("redline_scan", _redline_scan_node)
        builder.add_node("redline_finalize", _redline_finalize_node)
        builder.add_node("speaker_role_identification", _speaker_role_node)
        scoring_nodes = (
            "agent1_professional_identity", "agent2_psychological_quality",
            "agent3_appearance", "agent4_verbal", "agent5_thinking",
            "agent6_design", "agent7_implementation", "agent8_evaluation",
        )
        builder.add_edge(START, "speaker_role_identification")
        for node_name in scoring_nodes:
            builder.add_edge("speaker_role_identification", node_name)
        builder.add_edge(list(scoring_nodes), "redline_scan")
        builder.add_edge("redline_scan", "redline_finalize")
        builder.add_edge("redline_finalize", "agent9_chief_examiner")
        builder.add_edge("agent9_chief_examiner", END)
        return builder.compile()

    async def run(self, state: EvaluationState) -> EvaluationState:
        result = await self.graph.ainvoke(state)
        result.setdefault("metadata", {})
        result["metadata"].update(
            {
                "workflow_engine": "langgraph",
                "topology": "agent1-8_parallel; redline_after_scoring; chief_examiner_with_targeted_reassessment",
            }
        )
        result["status"] = "completed"
        return result

    async def run_candidate(
        self,
        candidate_id: str,
        facts: dict[str, Any],
        env_file: Path | None,
        *,
        score_teaching: bool = False,
        score_multimodal: bool = False,
        score_design: bool = False,
        score_text_dimensions: bool = False,
        extract_teaching: bool = False,
        extract_multimodal: bool = False,
        extract_only: bool = False,
        evaluate_chief: bool = False,
        enabled_agents: list[str] | None = None,
    ) -> dict[str, Any]:
        if score_text_dimensions:
            from agents.context import validate_text_stage_coverage

            validate_text_stage_coverage(facts)
        initial_state: EvaluationState = {
            "candidate_id": candidate_id,
            "facts": facts,
            "env_file": env_file,
            "options": {
                "score_teaching": score_teaching,
                "score_multimodal": score_multimodal,
                "score_design": score_design,
                "score_text_dimensions": score_text_dimensions,
                "extract_only": extract_only,
                "enabled_agents": enabled_agents if enabled_agents is not None else _enabled_modules(
                    score_teaching=score_teaching,
                    score_multimodal=score_multimodal,
                    score_design=score_design,
                    score_text_dimensions=score_text_dimensions,
                    evaluate_chief=evaluate_chief,
                    extract_teaching=extract_teaching,
                    extract_multimodal=extract_multimodal,
                ),
            },
            "evidence": {},
            "agent_outputs": {},
            "scores": {},
            "errors": {},
            "metadata": {},
            "status": "started",
        }
        state = await self.run(initial_state)
        return {
            "candidate_id": candidate_id,
            "modules": state.get("agent_outputs", {}),
            "evidence": state.get("evidence", {}),
            "scores": state.get("scores", {}),
            "metadata": state.get("metadata", {}),
            "status": state.get("status", "completed"),
        }


def empty_evaluation(candidate_id: str) -> dict[str, Any]:
    """准备未调用 Agent 时的同构报告模板。"""
    from scoring.report_builder import empty_report

    return empty_report(candidate_id)
