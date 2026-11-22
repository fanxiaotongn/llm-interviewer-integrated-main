"""将八个 Agent 的内部结果整理为单一、可读的 evaluation.json。"""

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
# Agent6 的 12 项取证按“内容/目标与重难点/学生主体”各四项归入三个评分要素。
AGENT6_EVIDENCE_GROUPS = {
    "content_alignment": range(1, 5),
    "objectives_difficulties": range(5, 9),
    "student_method": range(9, 13),
}


def _score_range_for_value(levels: Any, score: Any) -> list[float] | None:
    """Resolve the rubric interval for a validated numeric component score."""
    if not isinstance(levels, list) or not isinstance(score, (int, float)):
        return None
    for level in levels:
        bounds = level.get("score_range") if isinstance(level, dict) else None
        if (isinstance(bounds, list) and len(bounds) == 2
                and float(bounds[0]) <= float(score) <= float(bounds[1])):
            return [float(bounds[0]), float(bounds[1])]
    return None


def _score_range_for_band(levels: Any, band: Any) -> list[float] | None:
    if not isinstance(levels, list) or not isinstance(band, str):
        return None
    for level in levels:
        if isinstance(level, dict) and level.get("band") == band:
            bounds = level.get("score_range")
            if isinstance(bounds, list) and len(bounds) == 2:
                return [float(bounds[0]), float(bounds[1])]
    return None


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
                                  criterion_id=item.get("dimension_id", observed.get("dimension_id")),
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
            score_range = _score_range_for_value(spec.get("levels"), item.get("score"))
            rows.append({"id": key, "name": spec.get("name", key), "score": item.get("score"),
                         "max_score": spec.get("max_score"),
                         "level": item.get("level") or (f"{score_range[0]}—{score_range[1]}" if score_range else None),
                         "score_range": score_range, "confidence": item.get("confidence"),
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
            if module == "teaching_implementation" and item.get("id") == "content" and isinstance(item.get("c1_application"), dict):
                rows[-1]["c1_application"] = item["c1_application"]
    elif module == "teaching_evaluation":
        specs = {item["id"]: item for item in rubric.get("scoring", {}).get("dimensions", [])}
        for key in ("process_evaluation", "effect_evaluation"):
            item = details.get(key)
            if isinstance(item, dict):
                spec = specs.get(key, {})
                score_range = _score_range_for_band(spec.get("levels"), item.get("band"))
                rows.append({"id": key, "name": specs.get(key, {}).get("name", key), "score": item.get("score"),
                             "max_score": spec.get("max_score"), "level": item.get("band"),
                             "score_range": score_range, "confidence": item.get("confidence"),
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
        "runtime": {"usage": {}, "speaker_role_identification": None},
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
        input_resolution = details.get("input_resolution", {})
        if module == "teaching_design" and isinstance(input_resolution, dict):
            resolution_status = input_resolution.get("status")
            resolution_note = input_resolution.get("note")
            if resolution_status == "blank":
                warnings.append("教案为空：未进入Agent6正常评分流程，按约定计0分。")
            elif resolution_status == "readable_ocr":
                warnings.append("教案存在可读正文，已正常评分；OCR置信度低本身不作为扣分依据。")
            elif resolution_status == "readable_after_retry":
                warnings.append("教案正文经原始页重新识别后进入Agent6评分。")
            elif resolution_status == "ocr_unreadable":
                warnings.append(str(resolution_note or "OCR识别失败，暂不评分。"))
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
        if module == "teaching_implementation":
            c1 = details.get("c1") or (raw_evidence.get("c1") if isinstance(raw_evidence, dict) else None)
            if isinstance(c1, dict):
                # Audit-only subassessment: not a sixth summand of the /35 score.
                target["c1_subassessment"] = c1
                target["input_coverage"]["c1"] = {
                    "version": c1.get("version"), "status": c1.get("status"),
                    "input_sha256": c1.get("input_sha256"), "counted_in_total": False,
                }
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
        if status == "incomplete" and not summary:
            units = coverage.get("units", {})
            if units.get("failed"):
                summary = (f"{units['total']}个教学单元中有{len(units['failed'])}个观察失败；"
                           "已保留成功单元的观察，证据不完整，暂不能评分。")
            else:
                summary = _text(details.get("reason")) or "证据不完整，暂不能评分。"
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
        if status == "incomplete" and details.get("reason"):
            target["warnings"].append(str(details["reason"]))
        report["summary"]["scores"][agent_id] = score
        usage = raw.get("usage") or metadata.get("usage", {}).get(module)
        if usage:
            report["runtime"]["usage"][agent_id] = usage
    incomplete = [agent_id for agent_id, item in report["agents"].items() if item["status"] in {"incomplete", "error"}]
    skipped = [agent_id for agent_id, item in report["agents"].items() if item["status"] == "skipped"]
    report["summary"]["incomplete_agents"] = incomplete
    report["summary"]["skipped_agents"] = skipped
    values = [item["score"]["value"] for item in report["agents"].values()]
    if all(isinstance(value, (int, float)) for value in values):
        report["summary"]["total_score"] = round(sum(values), 2)
        report["status"] = "scored"
    elif incomplete:
        report["status"] = "incomplete"
    elif any(item["status"] == "evidence_only" for item in report["agents"].values()):
        report["status"] = "evidence_only"
    elif any(item["status"] == "scored" for item in report["agents"].values()):
        report["status"] = "partial"
    return report

