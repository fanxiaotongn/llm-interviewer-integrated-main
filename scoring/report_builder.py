"""将评分 Agent 与总考官结果整理为单一、可读的 evaluation.json。"""

from __future__ import annotations

import json
import re
from typing import Any

from config.rubrics.loader import load_rubric


AGENTS = (
    ("agent1", "professional_identity", "职业认知", 5),
    ("agent2", "psychological_quality", "心理素质", 5),
    ("agent3", "appearance", "仪态仪表", 5),
    ("agent4", "verbal", "言语表达", 15),
    ("agent5", "thinking", "思维品质", 15),
    ("agent6", "teaching_design", "教学设计", 10),
    ("agent7", "teaching_implementation", "教学实施", 35),
    ("agent8", "teaching_evaluation", "教学评价", 10),
)
# v2.7 的 12 项取证按“内容/目标与重难点/学生主体”各四项归入三个评分要素。
AGENT6_EVIDENCE_GROUPS = {
    "content_alignment": range(1, 5),
    "objectives_difficulties": range(5, 9),
    "student_method": range(9, 13),
}


def _list(value: Any) -> list[Any]:
    if value is None or value == "":
        return []
    return value if isinstance(value, list) else [value]


def _text(value: Any) -> str | None:
    parts = [str(item) for item in _list(value) if item is not None and str(item).strip()]
    return "\n".join(parts) if parts else None


def _times(value: Any) -> tuple[float | None, float | None]:
    if isinstance(value, (int, float)):
        return float(value), None
    numbers = re.findall(r"\d+(?:\.\d+)?", str(value or ""))
    return (float(numbers[0]) if numbers else None,
            float(numbers[1]) if len(numbers) > 1 else None)


def _add_evidence(
    output: list[dict[str, Any]], *, criterion_id: Any = None,
    criterion_name: str | None = None, direction: str | None = None,
    status: str | None = None, stage: str | None = None,
    unit_id: str | None = None, modality: str, time: Any = None,
    end: Any = None, asset: str | None = None, ranges: list[Any] | None = None,
    quote: Any = None, observation: Any = None, interpretation: Any = None,
    notes: Any = None, confidence: Any = None,
) -> None:
    start, parsed_end = _times(time)
    if end is not None:
        parsed_end = _times(end)[0]
    output.append({
        "id": f"E{len(output) + 1:02d}",
        "criterion_id": str(criterion_id) if criterion_id is not None else None,
        "criterion_name": criterion_name, "direction": direction, "status": status,
        "source": {"stage": stage, "unit_id": unit_id, "modality": modality,
                   "start": start, "end": parsed_end, "asset": asset,
                   "assets": [], "ranges": ranges or []},
        "quote": _text(quote), "observation": _text(observation),
        "interpretation": _text(interpretation), "notes": _list(notes),
        "confidence": confidence,
    })


def _normalise_evidence(
    module: str, raw: Any, facts: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    warnings: list[str] = []
    coverage: dict[str, Any] = {"stages": {}, "units": {}}
    assets_by_unit = {
        str(unit.get("unit_id")): unit.get("assets", {})
        for unit in facts.get("teaching_units", {}).get("items", [])
    }
    if module in {"professional_identity", "psychological_quality", "thinking"} and isinstance(raw, dict):
        for field, direction in (("positive_evidence", "positive"), ("negative_or_limiting_evidence", "limiting")):
            for item in raw.get(field, []):
                _add_evidence(evidence, modality="transcript", direction=direction,
                              stage=item.get("stage"), time=item.get("start"), end=item.get("end"),
                              quote=item.get("quote"), interpretation=item.get("interpretation"))
    elif module in {"appearance", "verbal"} and isinstance(raw, list):
        failed: list[str] = []
        unstructured: list[str] = []
        fallback: list[str] = []
        for unit in raw:
            unit_id = unit.get("unit_id")
            if unit.get("input_mode") == "keyframes_due_to_video_size":
                fallback.append(unit_id)
                warnings.append(f"{unit_id}: 视频超过内联请求上限，已改用关键帧；动态行为证据受限。")
            observed = unit.get("observation")
            if not isinstance(observed, dict) or observed.get("status") == "error":
                failed.append(unit_id)
                reason = observed.get("error", "观察失败") if isinstance(observed, dict) else "观察失败"
                warnings.append(f"{unit_id}: {reason}")
                continue
            before = len(evidence)
            if module == "appearance":
                for item in (observed.get("evidence_list") or []):
                    if not isinstance(item, dict):
                        continue
                    _add_evidence(evidence, modality="video", stage="teaching", unit_id=unit_id,
                                  criterion_id=observed.get("dimension_id"),
                                  criterion_name=observed.get("dimension_name"),
                                  time=item.get("absolute_time"), observation=item.get("observation"),
                                  asset=assets_by_unit.get(str(unit_id), {}).get("video"))
            else:
                for dimension in (observed.get("dimension_evidence") or []):
                    if not isinstance(dimension, dict):
                        continue
                    for item in (dimension.get("evidence_items") or []):
                        if not isinstance(item, dict):
                            continue
                        _add_evidence(evidence, modality="audio", stage="teaching", unit_id=unit_id,
                                      criterion_id=dimension.get("dimension_id"), time=item.get("timestamp"),
                                      observation=item.get("observation"), notes=item.get("indicator"),
                                      asset=assets_by_unit.get(str(unit_id), {}).get("audio"))
            if len(evidence) == before:
                unstructured.append(unit_id)
                warnings.append(f"{unit_id}: 模型返回内容未符合预期观察结构，原文已保留供复核。")
                _add_evidence(
                    evidence, modality="video" if module == "appearance" else "audio",
                    stage="teaching", unit_id=unit_id, status=observed.get("status", "unstructured"),
                    observation=json.dumps(observed, ensure_ascii=False),
                    asset=assets_by_unit.get(str(unit_id), {}).get("video" if module == "appearance" else "audio"),
                )
        coverage["units"] = {"total": len(raw), "observed": len(raw) - len(failed),
                             "failed": failed, "unstructured": unstructured,
                             "keyframe_fallback": fallback}
    elif module == "teaching_design" and isinstance(raw, dict):
        for item in raw.get("evidence_items", []):
            _add_evidence(evidence, modality="lesson_plan", criterion_id=item.get("id"),
                          criterion_name=item.get("name"), status=item.get("status"),
                          observation=item.get("evidence"), notes=item.get("missing_or_risk"),
                          confidence=item.get("confidence"))
    elif module == "teaching_implementation" and isinstance(raw, dict):
        for item in raw.get("evidence", raw.get("text_evidence", []) + raw.get("board_evidence", [])):
            visual = item.get("source") == "board_visual"
            visible = item.get("visible_evidence", [])
            visual_text = [part.get("description", "") if isinstance(part, dict) else str(part) for part in visible]
            timestamps = [part["timestamp"] for part in visible if isinstance(part, dict) and part.get("timestamp") is not None]
            notes = _list(item.get("missing_or_risk")) + _list(item.get("uncertainty"))
            if item.get("reference_ids"):
                notes.append("教材参考：" + "、".join(str(ref) for ref in item["reference_ids"]))
            for key, label in (("scope", "范围"), ("impact", "影响")):
                if item.get(key):
                    notes.append(f"{label}：{item[key]}")
            _add_evidence(evidence, modality="image" if visual else "transcript", stage="teaching",
                          criterion_id=item.get("id"), criterion_name=item.get("name"),
                          status=item.get("status"), observation=visual_text if visual else item.get("fact_evidence"),
                          interpretation=item.get("interpretation"),
                          ranges=timestamps if visual else item.get("time_ranges"), notes=notes,
                          confidence=item.get("confidence"))
            if visual:
                evidence[-1]["source"]["assets"] = [
                    image["path"] for image in raw.get("board_images", [])
                    if image.get("path") and image.get("timestamp") in timestamps
                ]
        coverage["units"] = {"board_images": len(raw.get("board_images", []))}
        textbook = raw.get("textbook_retrieval")
        if isinstance(textbook, dict):
            coverage["textbook"] = {
                "status": textbook.get("status"),
                "collection": textbook.get("collection"),
                "queries": textbook.get("queries", []),
                "sources": [
                    {key: reference.get(key) for key in ("ref_id", "chunk_id", "metadata", "topics")}
                    for reference in textbook.get("references", [])
                ],
            }
            if textbook.get("status") == "no_hits":
                warnings.append("教材检索没有命中分块；不能声称已完成知识核查。")
        if raw.get("board_error"):
            warnings.append(str(raw["board_error"]))
    elif module == "teaching_evaluation" and isinstance(raw, dict):
        for field in ("process_evaluation", "effect_evaluation"):
            for item in raw.get(field, []):
                _add_evidence(evidence, modality="transcript", stage="teaching", criterion_id=field,
                              time=item.get("time"), quote=item.get("quote"),
                              interpretation=item.get("interpretation"))
    return evidence, warnings, coverage


def _criteria(module: str, details: dict[str, Any], evidence: list[dict[str, Any]], rubric: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(details.get("element_scores"), list):
        for index, item in enumerate(details["element_scores"], 1):
            quotes = [str(value) for value in _list(item.get("evidence"))]
            refs = [row["id"] for row in evidence if row["quote"] and any(
                row["quote"] in quote or quote in row["quote"] for quote in quotes
            )]
            rows.append({"id": str(index), "name": item.get("element"), "score": item.get("score"),
                         "max_score": item.get("max_score"), "level": item.get("level"),
                         "score_range": None, "confidence": item.get("confidence"),
                         "reason": item.get("reason"), "evidence_ids": refs})
    elif isinstance(details.get("element_assessment"), dict):
        specs = {item["id"]: item for item in rubric.get("scoring", {}).get("elements", [])}
        for key, item in details["element_assessment"].items():
            spec = specs.get(key, {})
            criterion_ids = {str(value) for value in AGENT6_EVIDENCE_GROUPS.get(key, ())}
            rows.append({"id": key, "name": spec.get("name", key), "score": item.get("score"),
                         "max_score": spec.get("max_score"), "level": item.get("level"),
                         "score_range": None, "confidence": item.get("confidence"),
                         "reason": item.get("reason"), "evidence_ids": [
                             row["id"] for row in evidence if row["criterion_id"] in criterion_ids
                         ]})
    elif isinstance(details.get("dimensions"), list):
        for item in details["dimensions"]:
            criterion_ids = {str(value) for value in _list(item.get("supporting_evidence_ids"))}
            rows.append({"id": str(item.get("id")), "name": item.get("name"), "score": item.get("score"),
                         "max_score": item.get("max_score"), "level": item.get("band"),
                         "score_range": item.get("score_range"), "confidence": item.get("confidence"),
                         "reason": _text([
                             f"优势：{item['main_strength']}" if item.get("main_strength") else None,
                             f"不足：{item['main_problem']}" if item.get("main_problem") else None,
                             f"区间依据：{item['why_not_lower_band']}" if item.get("why_not_lower_band") else None,
                             f"未进入更高区间：{item['why_not_higher_band']}" if item.get("why_not_higher_band") else None,
                             item.get("reason"),
                         ]),
                         "evidence_ids": [row["id"] for row in evidence if row["criterion_id"] in criterion_ids]})
    elif module == "teaching_evaluation":
        specs = {item["id"]: item for item in rubric.get("scoring", {}).get("dimensions", [])}
        for key in ("process_evaluation", "effect_evaluation"):
            item = details.get(key)
            if isinstance(item, dict):
                rows.append({"id": key, "name": specs.get(key, {}).get("name", key), "score": item.get("score"),
                             "max_score": specs.get(key, {}).get("max_score"), "level": item.get("band"),
                             "score_range": None, "confidence": item.get("confidence"),
                             "reason": item.get("reason"), "evidence_ids": [
                                 row["id"] for row in evidence if row["criterion_id"] == key
                             ]})
    return rows


def empty_report(candidate_id: str) -> dict[str, Any]:
    agents = {}
    for agent_id, module, name, maximum in AGENTS:
        rubric = load_rubric("thinking_quality" if module == "thinking" else module)
        rubric_max = rubric.get("max_score", rubric.get("scoring", {}).get("max_score"))
        if rubric_max is not None and float(rubric_max) != maximum:
            raise ValueError(f"{agent_id} 满分与评分标准不一致：{maximum} / {rubric_max}")
        agents[agent_id] = {
            "name": name, "status": "pending",
            "score": {"value": None, "max": maximum, "level": None,
                      "method": "weighted_average" if agent_id in {"agent1", "agent2"} else "sum",
                      "weights": {}, "note": None},
            "criteria": [], "evidence": [],
            "assessment": {"summary": None, "strengths": [], "observations": [],
                           "limitations": [], "improvements": [], "confidence": None},
            "input_coverage": {"stages": {}, "units": {}}, "warnings": [],
            "rubric_version": rubric.get("rubric_version"),
        }
    return {
        "schema_version": "2.0", "candidate_id": candidate_id, "status": "prepared_only",
        "summary": {"total_score": None, "max_score": sum(item["score"]["max"] for item in agents.values()),
                    "scores": {agent_id: None for agent_id, *_ in AGENTS},
                    "incomplete_agents": [], "skipped_agents": []},
        "agents": agents, "reference_scores": {},
        "risk_review": {
            "status": "pending",
            "political_education": {"status": "pending", "findings": [], "limitations": []},
            "inherited_from_agent7": {
                "historical_facts": {"status": "pending", "findings": []},
                "question_requirements": {"status": "pending", "task_coverage": []},
                "board_content": {"status": "pending", "observations": []},
            },
        },
        "chief_examiner": {
            "status": "disabled", "model": None, "overall_review": None,
            "stage_reviews": [], "input_coverage": {}, "material_limitations": [],
        },
        "arbitration": {
            "status": "pending", "summary": None, "conflicts": [],
            "upstream_feedback": [], "human_review_required": False,
            "score_policy": "仲裁不直接修改评分。", "limitations": [],
        },
        "runtime": {"usage": {}, "speaker_role_identification": None},
    }


def _agent7_risk_checks(raw: dict[str, Any]) -> dict[str, Any]:
    details = raw.get("score_details") if isinstance(raw.get("score_details"), dict) else {}
    stages = details.get("stages") if isinstance(details.get("stages"), dict) else {}
    unresolved = details.get("unresolved_errors", [])
    fact_findings = [
        {"id": row.get("id"), "status": "confirmed_unresolved", "severity": row.get("severity"),
         "scope": row.get("scope"), "claim_ids": row.get("claim_ids", []),
         "evidence_ids": row.get("evidence_segment_ids", []), "reason": row.get("conflict")}
        for row in unresolved if isinstance(row, dict)
    ]
    decision = stages.get("decision_review", {})
    issue_groups = decision.get("issue_groups", []) if isinstance(decision, dict) else []
    fact_findings.extend(
        {"id": row.get("id"), "status": "uncertain", "severity": row.get("severity"),
         "scope": row.get("scope"), "claim_ids": row.get("claim_ids", []),
         "evidence_ids": row.get("evidence_segment_ids", []),
         "reason": row.get("conflict") or row.get("severity_reason")}
        for row in issue_groups if isinstance(row, dict) and row.get("status") == "uncertain"
    )
    fact_stage = stages.get("fact_verify")
    fact_status = "incomplete" if not isinstance(fact_stage, dict) else (
        "needs_review" if fact_findings else "clear"
    )

    teaching = stages.get("teaching", {}) if isinstance(stages.get("teaching"), dict) else {}
    task_coverage = teaching.get("task_coverage", [])
    task_blueprints = stages.get("task", {}).get("content_tasks", [])
    required_parts = {
        (task.get("id"), part.get("id")): part
        for task in task_blueprints if isinstance(task, dict)
        for part in task.get("essential_parts", []) if isinstance(part, dict)
    } if isinstance(task_blueprints, list) else {}
    missed_parts = []
    for task in task_coverage if isinstance(task_coverage, list) else []:
        if not isinstance(task, dict):
            continue
        for part in task.get("parts", []):
            if not isinstance(part, dict) or part.get("status") not in {"partial", "mentioned", "absent"}:
                continue
            blueprint = required_parts.get((task.get("task_id"), part.get("part_id")), {})
            if blueprint.get("importance") == "core":
                missed_parts.append({"task_id": task.get("task_id"), "importance": "core", **part})

    classroom = details.get("reviewed_classroom_features", {})
    if not isinstance(classroom, dict):
        classroom = {}
    organization = classroom.get("organization", {})
    interaction = classroom.get("interaction", {})
    if not isinstance(organization, dict):
        organization = {}
    if not isinstance(interaction, dict):
        interaction = {}
    board_stage = stages.get("board", {}) if isinstance(stages.get("board"), dict) else {}
    board_level = board_stage.get("content_level")
    status_maps = {
        "activity": {"implemented": "fulfilled", "partial": "partial", "absent": "absent",
                      "announced": "absent", "misaligned": "absent", "not_required": "absent"},
        "summary": {"effective": "fulfilled", "partial": "partial", "label_only": "absent", "absent": "absent"},
        "board": {"substantive_points": "fulfilled", "substantive_relations": "fulfilled",
                  "generic_titles": "partial", "discipline_labels": "partial", "unobservable": "incomplete"},
    }
    performance_checks = []
    flagged_performance = []
    task_stage = stages.get("task", {}) if isinstance(stages.get("task"), dict) else {}
    for requirement in task_stage.get("performance_requirements", []):
        if not isinstance(requirement, dict):
            continue
        kind = requirement.get("kind")
        status = "not_explicit_in_agent7_output"
        evidence_ids: list[Any] = []
        reason = "Agent7未提供该要求的直接覆盖状态"
        if kind == "activity":
            status = status_maps["activity"].get(organization.get("activity_status"), "incomplete")
            evidence_ids = organization.get("activity_segment_ids", [])
            reason = organization.get("activity_reason", "")
        elif kind == "summary":
            status = status_maps["summary"].get(organization.get("summary_status"), "incomplete")
            evidence_ids = organization.get("summary_segment_ids", [])
            reason = organization.get("summary_reason", "")
        elif kind == "questions":
            evidence_ids = interaction.get("question_segment_ids", [])
            status = "absent" if not evidence_ids else "observed"
            reason = "；".join(filter(None, [interaction.get("reason", ""),
                                              "互动承接=" + str(interaction.get("response_handling", "未知"))]))
        elif kind == "board":
            status = status_maps["board"].get(board_level, "incomplete")
            evidence_ids = [row.get("id") for row in board_stage.get("observations", [])
                            if isinstance(row, dict)]
            reason = "Agent7板书内容等级：" + str(board_level or "未知")
        elif kind == "duration":
            status = {"none": "fulfilled", "local": "partial", "major": "partial"}.get(
                organization.get("time_impact"), "not_explicit_in_agent7_output"
            )
            reason = organization.get("reason", "")
        elif kind == "introduction":
            status = "scored_by_agent7_A"
        check = {"requirement_id": requirement.get("id"),
                 "requirement_ids": requirement.get("requirement_ids", []), "kind": kind,
                 "description": requirement.get("description"), "status": status,
                 "evidence_ids": evidence_ids, "reason": reason}
        performance_checks.append(check)
        if status in {"absent", "partial"}:
            flagged_performance.append(check)

    task_status = "incomplete" if not task_coverage else (
        "needs_review" if missed_parts or flagged_performance else "clear"
    )
    board_observations = board_stage.get("observations", [])
    board_findings = [
        row for row in board_observations
        if isinstance(row, dict) and row.get("correctness") == "incorrect"
        and not row.get("correction_image_ids")
    ] if isinstance(board_observations, list) else []
    board_status = "incomplete" if not board_stage or board_level == "unobservable" else (
        "needs_review" if board_findings else "clear"
    )
    return {
        "historical_facts": {"status": fact_status, "findings": fact_findings,
                             "source": "agent7.score_details.unresolved_errors"},
        "question_requirements": {"status": task_status, "task_coverage": task_coverage,
                                  "flagged_parts": missed_parts,
                                  "performance_requirements": performance_checks,
                                  "flagged_performance_requirements": flagged_performance,
                                  "source": "agent7.stages.teaching.task_coverage"},
        "board_content": {"status": board_status, "observations": board_observations,
                          "flagged_observations": board_findings,
                          "source": "agent7.stages.board.observations"},
    }


def build_report(
    candidate_id: str, raw_modules: dict[str, Any], *,
    facts: dict[str, Any] | None = None, metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report = empty_report(candidate_id)
    facts = facts or {}
    metadata = metadata or {}
    report["reference_scores"] = facts.get("candidate", {}).get("reference_scores", {})
    report["runtime"]["speaker_role_identification"] = metadata.get("speaker_role_identification")
    report["runtime"]["workflow_engine"] = metadata.get("workflow_engine")
    chief = raw_modules.get("chief_examiner")
    chief_review = chief.get("review") if isinstance(chief, dict) else None
    if isinstance(chief_review, dict):
        report["chief_examiner"] = chief_review
        usage = chief.get("usage") or metadata.get("usage", {}).get("chief_examiner")
        if usage:
            report["runtime"]["usage"]["agent9"] = usage
    elif isinstance(chief, dict) and chief.get("status") != "skipped":
        report["chief_examiner"] = {
            "status": chief.get("status", "pending"),
            "model": chief.get("model"),
            "overall_review": chief.get("overall_review"),
            "stage_reviews": chief.get("stage_reviews", []),
            "input_coverage": chief.get("input_coverage", {}),
            "material_limitations": chief.get("material_limitations", []),
        }
        chief_usage = chief.get("usage") or metadata.get("usage", {}).get("chief_examiner")
        if chief_usage:
            report["runtime"]["usage"]["agent9"] = chief_usage
    arbitration_raw = raw_modules.get("arbitration")
    if isinstance(chief_review, dict):
        # Keep the legacy field as a view of the merged Agent, including its usage.
        report["arbitration"] = chief_review
    elif isinstance(arbitration_raw, dict):
        arbitration = arbitration_raw.get("arbitration")
        if isinstance(arbitration, dict):
            report["arbitration"] = arbitration
            report["arbitration"]["status"] = arbitration_raw.get("status", arbitration.get("status", "incomplete"))
        else:
            report["arbitration"]["status"] = arbitration_raw.get("status", "incomplete")
            report["arbitration"]["limitations"] = ["仲裁Agent没有返回结构化结果。"]
        arbitration_usage = arbitration_raw.get("usage") or metadata.get("usage", {}).get("arbitration")
        if arbitration_usage:
            report["runtime"]["usage"]["agent10"] = arbitration_usage
    redline_raw = raw_modules.get("redline_detection", {})
    political_review = redline_raw.get("risk_review", {}) if isinstance(redline_raw, dict) else {}
    if not isinstance(political_review, dict):
        political_review = {}
    inherited_checks = _agent7_risk_checks(raw_modules.get("teaching_implementation", {}))
    agent7_raw = raw_modules.get("teaching_implementation", {})
    if not redline_raw and (not isinstance(agent7_raw, dict) or agent7_raw.get("status", "pending") in {"pending", "skipped"}):
        risk_status = "pending"
    else:
        statuses = [political_review.get("status", "incomplete"),
                    *(item.get("status", "incomplete") for item in inherited_checks.values())]
        if "needs_review" in statuses:
            risk_status = "needs_review"
        elif all(status == "clear" for status in statuses):
            risk_status = "clear"
        elif all(status == "pending" for status in statuses):
            risk_status = "pending"
        else:
            risk_status = "incomplete"
    report["risk_review"] = {
        "status": risk_status,
        "political_education": political_review,
        "inherited_from_agent7": inherited_checks,
    }
    if isinstance(redline_raw, dict) and redline_raw.get("usage"):
        report["runtime"]["usage"]["redline_detection"] = redline_raw["usage"]
    for agent_id, module, _, maximum in AGENTS:
        raw = raw_modules.get(module, {})
        target = report["agents"][agent_id]
        status = raw.get("status", "pending")
        target["status"] = "evidence_only" if status == "evidence_extracted" else status
        details = raw.get("score_details") if isinstance(raw.get("score_details"), dict) else {}
        raw_evidence = raw.get("evidence")
        if module == "teaching_implementation" and (
            details.get("format") == "agent7_seven_v2"
            or isinstance(raw_evidence, dict) and raw_evidence.get("format") == "agent7_seven_sources"
        ):
            from scoring.agent7_report import populate

            populate(target, raw)
            report["summary"]["scores"][agent_id] = target["score"]["value"]
            usage = raw.get("usage") or metadata.get("usage", {}).get(module)
            if usage:
                report["runtime"]["usage"][agent_id] = usage
            continue
        if module == "teaching_evaluation" and raw_evidence is None and details:
            raw_evidence = {
                key: details.get(key, {}).get("evidence", [])
                for key in ("process_evaluation", "effect_evaluation")
            }
        evidence, warnings, coverage = _normalise_evidence(module, raw_evidence, facts)
        target["evidence"] = evidence
        target["warnings"] = warnings
        target["input_coverage"] = coverage
        if module in {"professional_identity", "psychological_quality", "thinking"}:
            segments = facts.get("transcript", {}).get("items", [])
            target["input_coverage"]["stages"] = {
                stage: sum(item.get("stage") == stage for item in segments)
                for stage in ("structured_qa", "teaching", "defense")
            }
        rubric = load_rubric("thinking_quality" if module == "thinking" else module)
        target["criteria"] = _criteria(module, details, evidence, rubric)
        score = details.get("score", raw.get("score"))
        if module == "teaching_evaluation" and score is None and details:
            parts = [details.get(key, {}).get("score") for key in ("process_evaluation", "effect_evaluation")]
            if all(isinstance(part, (int, float)) for part in parts):
                score = round(sum(parts), 2)
        if status != "scored" or not isinstance(score, (int, float)):
            score = None
        breakdown = details.get("scoring_breakdown", {})
        target["score"] = {
            "value": score, "max": maximum, "level": details.get("level"),
            "method": "weighted_average" if agent_id in {"agent1", "agent2"} else "sum",
            "weights": breakdown.get("weights", {}),
            "note": breakdown.get("weight_policy"),
        }
        evidence_limits = raw_evidence.get("evidence_limitations") if isinstance(raw_evidence, dict) else None
        dimensions = details.get("dimensions", []) if isinstance(details.get("dimensions"), list) else []
        strengths = _list(details.get("strengths")) + [
            f"{item.get('name', item.get('id', '分项'))}：{item['main_strength']}"
            for item in dimensions if item.get("main_strength")
        ]
        limitations = _list(details.get("limitation") or details.get("weaknesses") or evidence_limits)
        limitations.extend(
            f"{item.get('name', item.get('id', '分项'))}：{item['main_problem']}"
            for item in dimensions if item.get("main_problem")
        )
        summary = _text(details.get("overall_observation") or details.get("score_reason")
                        or details.get("comment") or raw.get("comment"))
        if module == "teaching_evaluation" and details:
            parts = []
            for key, name in (("process_evaluation", "过程性评价"), ("effect_evaluation", "教学效果评价")):
                item = details.get(key, {})
                if isinstance(item, dict) and isinstance(item.get("score"), (int, float)):
                    parts.append(f"{name}{item['score']}/5分：{item.get('reason') or '依据见分项理由'}")
                if isinstance(item, dict) and item.get("limitation"):
                    limitations.append(f"{name}：{item['limitation']}")
            summary = "；".join(parts) if parts else summary
        if status in {"incomplete", "error"} and not summary:
            units = coverage.get("units", {})
            if units.get("failed"):
                summary = (f"{units['total']}个教学单元中有{len(units['failed'])}个观察失败；"
                           "已保留成功单元的观察，证据不完整，暂不能评分。")
            else:
                summary = _text(details.get("reason")) or (
                    "Agent运行失败，原因见 warnings。" if status == "error" else "证据不完整，暂不能评分。"
                )
            if units.get("unstructured"):
                summary += f"另有{len(units['unstructured'])}个单元返回非标准观察，已保留待复核。"
        target["assessment"] = {
            "summary": summary,
            "strengths": strengths,
            "observations": _list(raw_evidence.get("cross_stage_observations")
                                  if isinstance(raw_evidence, dict) else None),
            "limitations": limitations,
            "improvements": _list(details.get("improvement")) + _list(details.get("improvement_suggestions")),
            "confidence": details.get("confidence"),
        }
        if status in {"incomplete", "error"} and details.get("reason"):
            target["warnings"].append(str(details["reason"]))
        report["summary"]["scores"][agent_id] = score
        usage = raw.get("usage") or metadata.get("usage", {}).get(module)
        if usage:
            report["runtime"]["usage"][agent_id] = usage
    if isinstance(chief_review, dict):
        final_assessments = chief.get("final_assessments", {})
        for agent_id, module, _, _ in AGENTS:
            reviewed = final_assessments.get(module)
            if reviewed is None:
                continue
            target = report["agents"][agent_id]
            for field in ("score", "criteria", "sections"):
                if field in reviewed:
                    target[field] = reviewed[field]
            history = chief_review["score_history"][module]
            target["score_history"] = history
            review_reason = chief_review["reassessments"][module]["reason"]
            decision_reasons = [
                decision["reason"] for decision in chief_review["decisions"]
                if any(change["target_agent"] == module for change in decision["adjustments"])
            ]
            target["assessment"]["summary"] = "\n".join([review_reason, *decision_reasons])
            report["summary"]["scores"][agent_id] = history["final"]
    incomplete = [agent_id for agent_id, item in report["agents"].items() if item["status"] in {"incomplete", "error"}]
    skipped = [agent_id for agent_id, item in report["agents"].items() if item["status"] == "skipped"]
    report["summary"]["incomplete_agents"] = incomplete
    report["summary"]["skipped_agents"] = skipped
    values = [item["score"]["value"] for item in report["agents"].values()]
    if all(isinstance(value, (int, float)) for value in values):
        report["summary"]["total_score"] = round(sum(values), 2)
        report["status"] = "scored"
        if isinstance(chief_review, dict) and chief_review["human_review_required"]:
            report["summary"]["provisional"] = True
    elif incomplete:
        report["status"] = "incomplete"
    elif any(item["status"] == "evidence_only" for item in report["agents"].values()):
        report["status"] = "evidence_only"
    elif any(item["status"] == "scored" for item in report["agents"].values()):
        report["status"] = "partial"
    elif chief and chief.get("status") == "completed":
        report["status"] = "chief_assessed"
    elif isinstance(chief, dict) and chief.get("status") == "incomplete":
        report["status"] = "incomplete"
    return report

