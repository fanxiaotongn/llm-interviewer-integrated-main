"""Production C1 v3: task blueprint -> verbatim evidence -> independent review.

The /6 grade is an auditable subassessment, not an extra summand in Agent7 /35.
No imports from experiments, no frozen experimental observations or expert labels.
"""

from copy import deepcopy
import json
from pathlib import Path

from agents.deepseek_client import call_json
from .inputs import build_context, context_digest
from .validation import ContractError, build_prompt, validate


RULES = json.loads((Path(__file__).resolve().parents[2] / "config" / "rubrics" /
                    "agent7_c1.json").read_text(encoding="utf-8"))
VERSION = RULES["version"]
STAGES = ("c1_task", "c1_assess", "c1_review")


def assess(facts, env_file=None):
    try:
        context = build_context(facts)
    except ValueError as error:
        return {"version": VERSION, "status": "incomplete", "reason": str(error)}, {"calls": 0}
    stages, usage = {}, {}
    for stage in STAGES:
        system, user = build_prompt(stage, RULES, context, {}, stages)
        value, first_usage = call_json(system, user, env_file)
        usage[stage] = {"first_call": first_usage, "repair_call": None}
        try:
            validate(stage, value, context, stages, RULES)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            # One bounded structural repair; never silently edit quotations or scores.
            repair = user + "\n上次输出未通过契约核验，请依据原话重新判断，返回完整JSON。问题：" + str(error)
            repair += "\n上次输出：" + json.dumps(value, ensure_ascii=False)
            value, repair_usage = call_json(system, repair, env_file)
            usage[stage]["repair_call"] = repair_usage
            validate(stage, value, context, stages, RULES)
        stages[stage] = value
    review = stages["c1_review"]
    status = "reviewed" if review["consistency"]["status"] == "consistent" else "needs_review"
    return {
        "version": VERSION, "source_version": RULES["source_version"], "status": status,
        "max_score": 6, "counted_in_total": False,
        "input_sha256": context_digest(context), "inputs": context,
        "task": stages["c1_task"], "initial_assessment": stages["c1_assess"], "review": review,
        "grade": deepcopy(review["grade"]),
    }, usage


def validate_result(result, facts=None):
    """Revalidate persisted evidence before formal scoring; old caches cannot bypass C1."""
    if not isinstance(result, dict) or result.get("version") != VERSION:
        raise ContractError("正式评分缺少当前版本C1原话取证结果；请重新提取Agent7证据")
    if result.get("status") != "reviewed":
        raise ContractError(result.get("reason") or "C1证据尚待复核，不发布总分")
    context = result.get("inputs")
    if not isinstance(context, dict) or context_digest(context) != result.get("input_sha256"):
        raise ContractError("C1输入校验失败")
    if facts is not None and context_digest(build_context(facts)) != result["input_sha256"]:
        raise ContractError("C1证据与当前题目或试讲输入不一致")
    stages = {"c1_task": result.get("task"), "c1_assess": result.get("initial_assessment"),
              "c1_review": result.get("review")}
    for stage in STAGES:
        validate(stage, stages[stage], context, stages, RULES)
    if result["review"]["consistency"]["status"] != "consistent":
        raise ContractError("C1原话支持仍待复核")
    if result.get("grade") != result["review"]["grade"]:
        raise ContractError("C1汇总分与最终复核不一致")


def scoring_context(result):
    """Only the final audited coverage goes to formal grading, not superseded guesses."""
    return {"version": VERSION, "grade": result["grade"],
            "task": result["task"], "review": result["review"],
            "counted_in_total": False,
            "integration": "C1/6是内容落实子评，供content/10选档，不相加也不按比例换算。"}
