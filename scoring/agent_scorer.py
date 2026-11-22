"""各 Agent 共用的评分调用底层；评分入口仍由具体 Agent 暴露。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents.deepseek_client import call_json


RUBRIC_FILES = {
    "teaching_implementation": "agent7_implementation.json",
    "teaching_evaluation": "agent8_evaluation.json",
    "appearance": "agent3_appearance.json",
    "verbal": "agent4_verbal.json",
}
RUBRIC_PATH = Path(__file__).resolve().parents[1] / "config" / "rubrics"


def load_scoring_rubric(module: str) -> dict[str, Any]:
    """加载并统一旧版评分器与实验 v3 rubric 的结构。"""

    filename = RUBRIC_FILES[module]
    payload = json.loads((RUBRIC_PATH / filename).read_text(encoding="utf-8"))
    if module == 'teaching_implementation' and isinstance(payload.get('criteria'), list):
        return {'label': module, 'rubric_version': payload['rubric_version'], 'max_score': payload['max_score'],
                'dimensions': payload['criteria'], 'rules': payload['general_rules'],
                'scoring_policy': {'engine': 'agents.agent7_seven', 'direct_generic_scoring': False}}
    if "scoring" in payload and module in {"teaching_implementation", "teaching_evaluation"}:
        scoring = payload["scoring"]
        return {
            "label": module,
            "rubric_version": payload.get("rubric_version"),
            "max_score": payload.get("max_score"),
            "dimensions": scoring.get("dimensions", []),
            "rules": scoring.get("rules", []),
            "scoring_policy": scoring,
            "c1_component": payload.get("c1_component"),
        }
    if isinstance(payload.get("modules"), dict):
        return payload["modules"][module]

    module_id = {
        "appearance": "appearance_manner",
        "verbal": "verbal_expression",
    }[module]
    source = next(row for row in payload["modules"] if row.get("module_id") == module_id)
    dimensions = []
    for dimension in source.get("dimensions", []):
        levels = {
            level["level"]: level.get("score_range", [])
            for level in dimension.get("performance_levels", [])
        }
        dimensions.append({
            "id": dimension.get("dimension_name", dimension.get("dimension_id")),
            "dimension_id": dimension.get("dimension_id"),
            "max_score": dimension.get("max_score"),
            "levels": levels,
            "primary_modalities": dimension.get("primary_modalities", []),
            "observable_indicators": dimension.get("observable_indicators", []),
            "uses_acoustic_features": dimension.get("uses_acoustic_features", []),
            "performance_levels": dimension.get("performance_levels", []),
            "hard_rules": dimension.get("hard_rules", []),
        })
    return {
        "rubric_id": payload.get("rubric_id"),
        "rubric_version": payload.get("rubric_version"),
        "label": source.get("module_name", module),
        "max_score": source.get("max_score"),
        "dimensions": dimensions,
        "scoring_policy": payload.get("scoring_policy", {}),
        "acoustic_features": payload.get("acoustic_features", {}),
    }


def _validate_reasoned_module_result(
    module: str, rubric: dict[str, Any], result: Any
) -> list[str]:
    """Validate Agent3/4 band, score-range, and required rationale fields."""
    if not isinstance(result, dict):
        return ["根节点必须是JSON对象"]
    rows = result.get("dimensions")
    if not isinstance(rows, list):
        return ["dimensions必须为数组"]
    expected = {str(item["id"]): item for item in rubric["dimensions"]}
    actual = {str(row.get("id")): row for row in rows if isinstance(row, dict)}
    errors: list[str] = []
    if set(actual) != set(expected):
        return ["评分维度不完整或名称不匹配"]

    subtotal = 0.0
    for dimension_id, criterion in expected.items():
        row = actual[dimension_id]
        try:
            score = float(row.get("score"))
        except (TypeError, ValueError):
            errors.append(f"{dimension_id}: score不是数字")
            continue
        subtotal += score
        if not 0 <= score <= float(criterion["max_score"]):
            errors.append(f"{dimension_id}: score超出0-{criterion['max_score']}")
            continue
        selected = next((
            level for level in criterion.get("performance_levels", [])
            if float(level["score_range"][0]) <= score <= float(level["score_range"][1])
        ), None)
        if selected is None:
            errors.append(f"{dimension_id}: score未落入rubric档位")
            continue
        if row.get("band") != selected["level"]:
            errors.append(
                f"{dimension_id}: score={score}对应{selected['level']}档，返回{row.get('band')}"
            )
        try:
            returned_range = [float(value) for value in row.get("score_range", [])]
        except (TypeError, ValueError):
            returned_range = []
        expected_range = [float(value) for value in selected["score_range"]]
        if returned_range != expected_range:
            errors.append(f"{dimension_id}: score_range应为{expected_range}，返回{returned_range}")
        for field in ("main_strength", "main_problem", "why_not_lower_band", "why_not_higher_band"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                errors.append(f"{dimension_id}: {field}为空")

    # This derived arithmetic is calculated locally after validating each band
    # and score. A wrong model total must not trigger another generation call.
    return errors


def _validate_c1_application(result: Any, c1: dict[str, Any], policy: dict[str, Any]) -> list[str]:
    """Reject contradictory coverage/grade, never replace a grade with a fixed ceiling."""
    if not isinstance(result, dict) or not isinstance(result.get("dimensions"), list):
        return ["缺少维度评分"]
    content = next((row for row in result["dimensions"]
                    if isinstance(row, dict) and row.get("id") == "content"), {})
    applied = content.get("c1_application")
    if not isinstance(applied, dict):
        return ["content缺少c1_application，必须说明最终C1如何影响选档"]
    errors = []
    if applied.get("version") != c1["version"] or applied.get("band_id") != c1["grade"]["band_id"]:
        errors.append("content使用的C1版本或档位与最终复核不一致")
    if applied.get("overall_impact") != c1["review"]["overall_impact"]:
        errors.append("content使用的目标损失结论与最终C1不一致")
    goal_ids = applied.get("goal_ids")
    allowed = {row["id"] for row in c1["task"]["goals"]}
    if not isinstance(goal_ids, list) or not goal_ids or any(
        not isinstance(gid, str) or gid not in allowed for gid in goal_ids
    ):
        errors.append("content必须引用实际C1目标编号")
    for key in ("coverage_effect", "other_content_factors", "score_reason"):
        if not isinstance(applied.get(key), str) or not applied[key].strip():
            errors.append("content缺少C1综合选档理由：" + key)
    if 6 not in (content.get("supporting_evidence_ids") or []):
        errors.append("content必须引用第6项内容落实证据")
    score = content.get("score")
    maximum = policy["eligible_content_max"][c1["grade"]["band_id"]]
    if type(score) not in (int, float) or not 0 <= score <= maximum:
        errors.append(f"content分数与已复核的内容完整性矛盾，当前最高允许档位上沿为{maximum}；重新选档，不自动取上沿")
    return errors


def score_module(
    module: str,
    evidence: list[dict[str, Any]],
    env_file: Path | None = None,
    *,
    context: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rubric = load_scoring_rubric(module)
    if rubric.get('scoring_policy', {}).get('direct_generic_scoring') is False:
        raise ValueError('新版Agent7必须通过agents.agent7_implementation运行七分项引擎，不能使用旧通用五维求和评分')
    if not evidence:
        raise ValueError(f"{module}: 没有可用证据，不能评分")
    failed = [
        row.get("unit_id") for row in evidence
        if isinstance(row.get("observation"), dict) and row["observation"].get("status") == "error"
    ]
    if failed:
        raise ValueError(f"{module}: 以下单元观察失败，不能把缺失证据当作零分：{failed}")
    if module in {"appearance", "verbal"}:
        def has_observable_items(observation: dict[str, Any]) -> bool:
            if module == "appearance":
                return any(isinstance(item, dict) for item in (observation.get("evidence_list") or []))
            return any(
                isinstance(dimension, dict) and any(
                    isinstance(item, dict) for item in (dimension.get("evidence_items") or [])
                )
                for dimension in (observation.get("dimension_evidence") or [])
            )

        unstructured = [
            row.get("unit_id") for row in evidence
            if not isinstance(row.get("observation"), dict)
            or not has_observable_items(row["observation"])
        ]
        if unstructured:
            raise ValueError(f"{module}: 以下单元缺少可核查的结构化观察，不能评分：{unstructured}")
    dimensions_schema = []
    for criterion in rubric["dimensions"]:
        dimension_schema = {
            "id": criterion["id"],
            "name": criterion.get("name", criterion["id"]),
            "band": "",
            "score_range": [],
            "score": 0.0,
            "max_score": criterion.get("max_score"),
            "main_strength": "",
            "main_problem": "",
            "why_not_lower_band": "",
        }
        if module not in {"appearance", "verbal"}:
            dimension_schema["supporting_evidence_ids"] = (
                [] if module == "teaching_implementation" else criterion.get("evidence_ids", [])
            )
        if module in {"teaching_implementation", "appearance", "verbal"}:
            dimension_schema["why_not_higher_band"] = ""
        if module == "teaching_implementation" and criterion["id"] == "content" and (context or {}).get("c1"):
            dimension_schema["c1_application"] = {
                "version": "", "band_id": "", "overall_impact": "", "goal_ids": [],
                "coverage_effect": "", "other_content_factors": "", "score_reason": "",
            }
        dimensions_schema.append(dimension_schema)
    schema = {
        "module": module,
        "score": 0.0,
        "max_score": rubric["max_score"],
        "dimensions": dimensions_schema,
        "dimension_scores": {row["id"]: 0.0 for row in rubric["dimensions"]},
        "comment": "",
    }
    system = """你是教师资格面试评分员。只能依据提供的证据评分，不能补造视频、音频或转录中没有出现的事实。
先按评分标准分别给出维度分，再计算总分。无法判断不是负面证据，不得仅因证据缺失直接判低档；说明证据边界。
只输出严格 JSON，不要输出 Markdown。"""
    agent7_instruction = (
        "\n教学实施专用要求：每维从其 evidence_ids 中选择 1—4 个实际决定区间的证据编号填入 "
        "supporting_evidence_ids，不得照抄全部编号或引用‘无法判断’项。"
        "main_strength、main_problem、why_not_lower_band 和 why_not_higher_band 均须说明教学功能与证据的关系；"
        "已在最高或最低区间时说明没有相邻区间。score_range 必须填写所选的原始区间，不要先给分再倒推区间。"
        "言语表达指标、提问/等待次数和未经音频/人工证据核实的转写疑点不得单独决定本模块分数。逐字引用内容必须与输入转写一致；不得把输入未提供的遮挡、空白或缺失写进评分理由。"
        "内容维度先区分已核实且未纠正的核心错误、局部错误、当场纠正和转写疑点；多处未纠正的核心错误不能放进5.5分及以上区间。"
        "板书第11项 content_level=none 时板书最高2分，outline_only 时最高4分；评分理由只能引用证据列出的帧和可见事实。若证据指出一帧无遮挡且可见某项字迹，不得再把该项描述为被遮挡或未写。证据摘要没有逐字抄录某项板书，不等于原图缺少该内容；只有证据明确记载可见空白、缺失或无法辨认，才可作为相应缺陷。字迹清楚不能补偿实质内容不足。"
        "板书6.5分及以上还必须同时满足：第11项为 substantive；图像证据的 readability 为 clear；板书结构完整；并且 board_alignment_context 中存在与板书时间相近、内容确实对应的讲授证据。仅时间接近不等于配合，静态图本身不能证明配合。没有时间对应的讲授依据时，不得进入6.5—8分档；这表示高档条件未获证据支持，不得把信息缺失写成考生缺陷。内容实质但文字部分难辨或展开不足时，应在4.5—6分档内按证据质量取分。"
        "客观事实卡片 time_use.clearly_early_end 为 true 时，教学组织不能进入6—7分区间；"
        "硬性区间规则：若完整试讲少于10分钟的70%，且第14项证据状态为‘明确不足’或‘部分支持’、影响为‘中度’或‘重大’，教学组织只能选2.5—4分，不能选4.5分及以上；只有第14项证据表明核心任务基本完成且展开充分，才可选4.5—5.5分。"
        "无生试讲没有真实学生反应不是缺陷，不得据此扣互动或组织分。\n"
        if module == "teaching_implementation" else ""
    )
    reasoned_module_instruction = ""
    c1 = (context or {}).get("c1") if module == "teaching_implementation" else None
    if c1:
        agent7_instruction += (
            "\nC1已按题目预定目标、原话取证、最终独立复核完成。必须使用c1.review，不得替考生补写或用初评覆盖最终结论。"
            "C1/6只影响content/10的内容完整性选档，不相加也不线性换算。按c1_component.eligible_content_max核验最高允许档位，"
            "再综合原第4/5/7项选同档或更低档，并独立判断档内分，不一律取上沿。不是任何core缺失就封顶。"
            "content的supporting_evidence_ids必须包含6；c1_application说明具体目标落实与缺口、其他内容因素及综合选档理由。"
            "其余四个维度仍按各自证据评分，不能因C1缺口自动扣动机、互动、板书或组织分。\n"
        )
    if module in {"appearance", "verbal"}:
        reasoned_module_instruction = (
            "\nAgent3/4专项要求：每个维度的main_strength、main_problem、why_not_lower_band、why_not_higher_band均须为非空字符串。"
            "why_not_higher_band用一句话说明当前证据为何不足以进入更高档；若已为最高档，说明最高档已满足。"
            "band、score_range和score必须互相一致；先按标准选档，再确定档内分数。"
        )
        if module == "appearance":
            reasoned_module_instruction += (
                "仪态仪表较高分必须有明确正向视频证据；证据不足不能当作负面表现，也不能推断额外优势。"
            )
        else:
            reasoned_module_instruction += (
                "互动维度的礼貌套语、提问形式和模拟回应不能单独支持A档；等待时长和提问数量不加不扣。"
                "赘词等派生指标需结合可核查例句与实际影响判断。"
            )
    user = f"""请对模块 {module} 评分。

评分标准：
{json.dumps(rubric, ensure_ascii=False, indent=2)}

客观事实卡片（仅辅助范围判断，不作为独立扣分项）：
{json.dumps(context or {}, ensure_ascii=False, indent=2)}

证据：
{json.dumps(evidence, ensure_ascii=False, indent=2)}

只输出以下结构：
{json.dumps(schema, ensure_ascii=False, indent=2)}

要求：先为每个维度判断 score_range/band，再在该区间内给 score；score 等于各维度 score 之和，不能超过 max_score。
单次局部问题不能直接导致最低档；同一事实不得在多个维度重复大幅扣分。{agent7_instruction}{reasoned_module_instruction}"""
    if module in {"appearance", "verbal"}:
        first_result, first_usage = call_json(system, user, env_file)
        result = first_result
        retry_usage = None
        validation_errors = _validate_reasoned_module_result(module, rubric, result)
        if validation_errors:
            repair_prompt = (
                user
                + "\n上次输出未通过一致性核验，请返回修正后的完整JSON。"
                "分数、band、score_range须与同一档一致，且补全所有必填理由。"
                "若评分理由与分数冲突，按rubric和证据重新判断。问题："
                + json.dumps(validation_errors, ensure_ascii=False)
                + "\n上次结果："
                + json.dumps(result, ensure_ascii=False)
            )
            result, retry_usage = call_json(system, repair_prompt, env_file)
            validation_errors = _validate_reasoned_module_result(module, rubric, result)
        if validation_errors:
            raise ValueError(f"{module}: DeepSeek输出仍未通过核验：" + "；".join(validation_errors))
        usage = {"first_call": first_usage, "retry_call": retry_usage}
    else:
        result, usage = call_json(system, user, env_file)
        if c1:
            errors = _validate_c1_application(result, c1, rubric["c1_component"])
            if errors:
                first_usage = usage
                repair = user + "\n内容选档未通过C1一致性核验，请重评并返回完整JSON，不自动取封顶值。问题："
                repair += json.dumps(errors, ensure_ascii=False) + "\n上次输出：" + json.dumps(result, ensure_ascii=False)
                result, repair_usage = call_json(system, repair, env_file)
                usage = {"first_call": first_usage, "c1_repair_call": repair_usage}
                errors = _validate_c1_application(result, c1, rubric["c1_component"])
                if errors:
                    raise ValueError("教学内容C1一致性核验失败：" + "；".join(errors))
    result["module"] = module
    result["max_score"] = rubric["max_score"]
    if isinstance(result.get("dimensions"), list):
        expected = {str(row["id"]): float(row["max_score"]) for row in rubric["dimensions"]}
        actual = {str(row.get("id")): row for row in result["dimensions"] if isinstance(row, dict)}
        if set(actual) != set(expected):
            raise ValueError(f"{module}: 评分维度不完整或名称不匹配：{set(actual) ^ set(expected)}")
        for dimension_id, row in actual.items():
            value = float(row["score"])
            if not 0 <= value <= expected[dimension_id]:
                raise ValueError(f"{module}: {dimension_id} 分数超出 0-{expected[dimension_id]}")
            if module == "teaching_implementation":
                if dimension_id == "board":
                    board = next((item for item in evidence if isinstance(item, dict) and item.get("id") == 11), {})
                    content_level = board.get("content_level")
                    board_max = 2.0 if content_level == "none" else 4.0 if content_level == "outline_only" else None
                    if board_max is not None and value > board_max:
                        raise ValueError(f"{module}: 板书可见内容仅为{content_level}，不得高于{board_max}分")
                if dimension_id == "organization":
                    time_use = ((context or {}).get("time_use") or {})
                    time_evidence = next((item for item in evidence if isinstance(item, dict) and item.get("id") == 14), {})
                    if time_use.get("clearly_early_end") and value > 5.5:
                        raise ValueError(f"{module}: 完整试讲明显提前结束，教学组织不得进入6—7分区间")
                    if (time_use.get("clearly_early_end")
                            and time_evidence.get("status") in {"明确不足", "部分支持"}
                            and time_evidence.get("impact") in {"中度", "重大"}
                            and value > 4.0):
                        raise ValueError(f"{module}: 试讲明显提前结束且核心任务展开受影响，教学组织不得高于4分")
                if abs(value * 10 - round(value * 10)) > 1e-6:
                    raise ValueError(f"{module}: {dimension_id} 只能保留一位小数")
                criterion = next(item for item in rubric["dimensions"] if item["id"] == dimension_id)
                matching = next(
                    (level for level in criterion["levels"]
                     if level["score_range"][0] - 1e-6 <= value <= level["score_range"][1] + 1e-6),
                    None,
                )
                if matching is None:
                    raise ValueError(f"{module}: {dimension_id} 分数{value}未落入任何实验区间")
                declared = row.get("score_range")
                if not isinstance(declared, (list, tuple)) or len(declared) != 2:
                    raise ValueError(f"{module}: {dimension_id} 未声明有效的评分区间")
                try:
                    declared_range = [float(bound) for bound in declared]
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{module}: {dimension_id} 评分区间不是数字") from error
                if any(abs(actual_bound - expected_bound) > 1e-6 for actual_bound, expected_bound in zip(declared_range, matching["score_range"])):
                    raise ValueError(f"{module}: {dimension_id} 声明的区间与分数不一致")
                refs = row.get("supporting_evidence_ids")
                if not isinstance(refs, list) or not 1 <= len(refs) <= len(criterion["evidence_ids"]):
                    raise ValueError(f"{module}: {dimension_id} 缺少实际决定区间的证据编号")
                try:
                    selected_ids = [int(ref) for ref in refs]
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{module}: {dimension_id} 证据编号无效") from error
                available = {
                    int(item["id"]): item for item in evidence
                    if isinstance(item, dict) and str(item.get("id", "")).isdigit()
                }
                if len(set(selected_ids)) != len(selected_ids) or any(
                    item_id not in criterion["evidence_ids"]
                    or item_id not in available
                    or available[item_id].get("status") not in {"明确支持", "部分支持", "明确不足"}
                    for item_id in selected_ids
                ):
                    raise ValueError(f"{module}: {dimension_id} 引用了无效、跨维或无法判断的证据")
                for reason_key in ("main_strength", "main_problem", "why_not_lower_band", "why_not_higher_band"):
                    if not isinstance(row.get(reason_key), str) or not row[reason_key].strip():
                        raise ValueError(f"{module}: {dimension_id} 缺少区间依据：{reason_key}")
                row["score"] = value
                row["max_score"] = expected[dimension_id]
                row["name"] = criterion.get("name", dimension_id)
                row["band"] = matching["description"]
                row["supporting_evidence_ids"] = selected_ids
        result["dimension_scores"] = {
            str(row.get("id")): row.get("score")
            for row in result["dimensions"]
            if isinstance(row, dict) and row.get("id") is not None
        }
        if module in {'appearance', 'verbal'}:
            result['model_reported_score'] = result.get('score')
            result['aggregation_method'] = 'sum_validated_dimension_scores'
        result["score"] = round(sum(float(row["score"]) for row in actual.values()), 1)
    else:
        raise ValueError(f"{module}: 模型未返回维度评分")
    return result, usage
