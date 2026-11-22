"""基于 LangGraph 的考生评估工作流。"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Annotated, Any, TypedDict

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
    字典字段使用 reducer，支持未来 Agent3–9 并行写入各自结果。
    """

    candidate_id: str
    facts: dict[str, Any]
    env_file: Path | None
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


def _agent_error(module_name: str, error: Exception, *, stage: str,
                 evidence: Any = None, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    """Record a node-local failure so sibling LangGraph nodes can still finish."""
    message = f"{type(error).__name__}: {str(error)[:800]}"
    result: dict[str, Any] = {
        "status": "error",
        "score_details": {"status": "error", "score": None,
                          "reason": f"{stage}失败：{message}"},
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
    return enabled


def _structured_role_node(state: EvaluationState) -> dict[str, Any]:
    """只调用一次角色识别，为 Agent1/2/5 提供候选人证据边界。"""

    if not any(
        _enabled(state, name)
        for name in ("professional_identity", "psychological_quality", "thinking")
    ):
        return {"metadata": {"speaker_role_identification": {"status": "skipped"}}}

    from agents.context import facts_to_interview_segments
    from agents.deepseek_client import load_env
    from scoring.teacher_interview_experiment import Segment, infer_speaker_roles

    facts = state["facts"]
    items = facts_to_interview_segments(facts)
    if facts.get('_agent7_context'):
        items = [r for r in items if r.get('stage') == 'structured_qa']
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


def _speaker_role_node(state: EvaluationState) -> dict[str, Any]:
    """Publish one shared defense attribution before Agent1/2/5/7 run."""
    if not _enabled(state, "teaching_implementation"):
        return _structured_role_node(state)
    from preprocessing.interview_identity.shared import prepare
    facts = state["facts"]
    artifact = facts.get("_agent_output_root")
    artifact = Path(artifact) / "agent7_identity" if artifact else None
    try:
        enriched, identity = prepare(facts, state.get("env_file"),
                                     bundle=facts.get("_identity_bundle"), artifact_dir=artifact)
    except Exception as error:
        enriched = copy.deepcopy(facts)
        enriched['_agent7_identity_error'] = str(error)
        identity = {"available": False, "status": "error", "reason": str(error)}
    structured = _structured_role_node({**state, "facts": enriched})
    final_facts = structured.get("facts", enriched)
    structured_info = structured.get("metadata", {}).get("speaker_role_identification", {})
    metadata = {**identity, "structured_qa": structured_info,
                "model_calls": identity.get("model_calls", 0) + structured_info.get("model_calls", 0)}
    final_facts.setdefault("metadata", {})["speaker_role_identification"] = metadata
    if artifact:
        from preprocessing.interview_identity.support import write
        from agents.agent7_seven.shared_input import object_hash
        write(artifact / 'shared_roles.json', {
            'candidate_id': final_facts.get('candidate', {}).get('candidate_id'),
            'identity_metadata': metadata, 'original_facts_modified': False,
            'segments': [{'index': row.get('index'), 'stage': row.get('stage'),
                          'start': row.get('start'), 'end': row.get('end'),
                          'text_sha256': object_hash(row.get('text', '')),
                          'role': row.get('role'), 'usable_for_scoring': row.get('usable_for_scoring', True)}
                         for row in final_facts.get('transcript', {}).get('items', [])]})
    return {"facts": final_facts, "metadata": {"speaker_role_identification": metadata}}


def _appearance_node(state: EvaluationState) -> dict[str, Any]:
    if not _enabled(state, "appearance"):
        return _skipped_result("appearance")
    from agents.agent3_appearance import extract, score

    evidence, usage = extract(state["facts"], state.get("env_file"))
    result: dict[str, Any] = {"status": "evidence_extracted", "evidence": evidence}
    if state.get("options", {}).get("score_multimodal", False):
        try:
            scored, score_usage = score(evidence, state.get("env_file"))
        except ValueError as error:
            scored, score_usage = {"status": "incomplete", "score": None, "reason": str(error)}, {"calls": 0}
        result.update({"status": scored.get("status", "scored"), "score_details": scored})
        usage = {"extract": usage, "score": score_usage}
    return _record_agent_result("appearance", result, usage)


def _verbal_node(state: EvaluationState) -> dict[str, Any]:
    if not _enabled(state, "verbal"):
        return _skipped_result("verbal")
    from agents.agent4_verbal import extract, score

    evidence, usage = extract(state["facts"], state.get("env_file"))
    result: dict[str, Any] = {"status": "evidence_extracted", "evidence": evidence}
    if state.get("options", {}).get("score_multimodal", False):
        try:
            scored, score_usage = score(evidence, state.get("env_file"))
        except ValueError as error:
            scored, score_usage = {"status": "incomplete", "score": None, "reason": str(error)}, {"calls": 0}
        result.update({"status": scored.get("status", "scored"), "score_details": scored})
        usage = {"extract": usage, "score": score_usage}
    return _record_agent_result("verbal", result, usage)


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
    except ValueError as error:
        return _record_agent_result('teaching_implementation', {
            'status': 'incomplete', 'score_details': {'status': 'incomplete', 'score': None, 'reason': str(error)},
            'evidence': {}}, {'generation_calls': 0, 'input_error': str(error)})
    except Exception as error:
        return _agent_error("teaching_implementation", error, stage="七分项评分",
                            evidence={}, usage={"status": "error"})


def _design_node(state: EvaluationState) -> dict[str, Any]:
    if not _enabled(state, "teaching_design"):
        return _skipped_result("teaching_design")
    from agents.agent6_design import (
        blank_lesson_plan_score,
        extract,
        resolve_lesson_plan_input,
        score,
    )

    try:
        resolution, facts, ocr_usage = resolve_lesson_plan_input(
            state["facts"], state.get("env_file")
        )
    except Exception as error:
        return _agent_error("teaching_design", error, stage="教案输入判定",
                            evidence={"evidence_items": []}, usage={"ocr_retry": {"calls": 1}})
    if resolution == "blank":
        scored = blank_lesson_plan_score()
        return _record_agent_result(
            "teaching_design",
            {
                "status": "scored",
                "evidence": {"evidence_items": [], "input_resolution": facts["lesson_plan"]["input_resolution"]},
                "score_details": scored,
            },
            {"ocr_retry": ocr_usage, "extract": {"calls": 0}, "score": {"calls": 0}},
        )
    if resolution == "unscored":
        reason = "OCR识别失败，暂不评分。" \
            + str(facts.get("lesson_plan", {}).get("input_resolution", {}).get("note", ""))
        return _record_agent_result(
            "teaching_design",
            {
                "status": "incomplete",
                "evidence": {"evidence_items": [], "input_resolution": facts["lesson_plan"]["input_resolution"]},
                "score_details": {
                    "status": "incomplete",
                    "score": None,
                    "reason": reason,
                    "input_resolution": facts["lesson_plan"]["input_resolution"],
                },
            },
            {"ocr_retry": ocr_usage, "extract": {"calls": 0}, "score": {"calls": 0}},
        )

    try:
        evidence, extract_usage = extract(facts, state.get("env_file"))
    except ValueError as error:
        return _record_agent_result("teaching_design", {
            "status": "incomplete", "evidence": [],
            "score_details": {"status": "incomplete", "score": None, "reason": str(error)},
        }, {"ocr_retry": ocr_usage, "extract": {"calls": 0}, "score": {"calls": 0}})
    except Exception as error:
        return _agent_error("teaching_design", error, stage="证据提取",
                            evidence={"evidence_items": []},
                            usage={"ocr_retry": ocr_usage, "extract": {"calls": 1}})
    result: dict[str, Any] = {
        "status": "evidence_extracted",
        "evidence": evidence,
        "input_resolution": facts["lesson_plan"]["input_resolution"],
    }
    if state.get("options", {}).get("score_design", False):
        try:
            scored, score_usage = score(evidence, state.get("env_file"))
        except ValueError as error:
            scored, score_usage = {"status": "incomplete", "score": None, "reason": str(error)}, {"calls": 0}
        except Exception as error:
            scored = {"status": "error", "score": None,
                      "reason": f"评分失败：{type(error).__name__}: {str(error)[:800]}"}
            score_usage = {"status": "error", "error": f"{type(error).__name__}: {str(error)[:800]}"}
        scored["input_resolution"] = facts["lesson_plan"]["input_resolution"]
        result.update({"status": scored.get("status", "scored"), "score_details": scored})
        usage = {"ocr_retry": ocr_usage, "extract": extract_usage, "score": score_usage}
    else:
        usage = {"ocr_retry": ocr_usage, "extract": extract_usage, "score": {"calls": 0}}
    return _record_agent_result("teaching_design", result, usage)


def _text_dimension_node(
    state: EvaluationState, module_name: str, dimension: str
) -> dict[str, Any]:
    if not _enabled(state, module_name):
        return _skipped_result(module_name)
    from agents.text_dimension_common import extract_dimension, score_dimension

    evidence, usage = extract_dimension(dimension, state["facts"], state.get("env_file"))
    result: dict[str, Any] = {"status": "evidence_extracted", "evidence": evidence}
    if state.get("options", {}).get("score_text_dimensions", False):
        scored, score_usage = score_dimension(dimension, evidence, state.get("env_file"))
        result.update({"status": "scored", "score_details": scored})
        usage = {"extract": usage, "score": score_usage}
    return _record_agent_result(module_name, result, usage)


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

    if state.get("options", {}).get("score_teaching", False):
        try:
            scored, usage = evaluate(state["facts"], state.get("env_file"))
        except Exception as error:
            return _agent_error("teaching_evaluation", error, stage="找证据与评分",
                                evidence={"process_evaluation": [], "effect_evaluation": []},
                                usage={"calls": 1})
        result = {"status": "scored", "score_details": scored}
    else:
        try:
            evidence, usage = extract(state["facts"], state.get("env_file"))
        except Exception as error:
            return _agent_error("teaching_evaluation", error, stage="证据提取",
                                evidence={"process_evaluation": [], "effect_evaluation": []},
                                usage={"calls": 1})
        result = {"status": "evidence_extracted", "evidence": evidence}
    return _record_agent_result("teaching_evaluation", result, usage)


class EvaluationWorkflow:
    """Agent1–8 的 LangGraph 工作流。"""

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
        builder.add_node("speaker_role_identification", _speaker_role_node)
        for node_name in (
            "agent3_appearance",
            "agent4_verbal",
            "agent8_evaluation",
            "agent6_design",
        ):
            builder.add_edge(START, node_name)
            builder.add_edge(node_name, END)
        builder.add_edge(START, "speaker_role_identification")
        for node_name in (
            "agent7_implementation",
            "agent1_professional_identity",
            "agent2_psychological_quality",
            "agent5_thinking",
        ):
            builder.add_edge("speaker_role_identification", node_name)
            builder.add_edge(node_name, END)
        return builder.compile()

    async def run(self, state: EvaluationState) -> EvaluationState:
        result = await self.graph.ainvoke(state)
        result.setdefault("metadata", {})
        result["metadata"].update(
            {
                "workflow_engine": "langgraph",
                "topology": "shared_roles_then_agent1+agent2+agent5+agent7_parallel; agent3+agent4+agent6+agent8_parallel",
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
