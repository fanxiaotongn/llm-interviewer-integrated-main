"""Agent6：基于手写教案 OCR 的教学设计评分。"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from config.rubrics.loader import load_rubric
from agents.deepseek_client import call_json
from agents.qwen_client import call_json as call_qwen_json, file_as_data_url


AGENT6_RUBRIC = load_rubric("teaching_design")
SYSTEM_PROMPT = "你是教师资格证教案证据分析员。只输出合法JSON，不输出Markdown或额外解释。"
SCORING_SYSTEM_PROMPT = "你是教师资格证教学设计评分员。只输出合法JSON，不输出Markdown或额外解释。"

def _load_facts(facts: dict[str, Any] | Path) -> dict[str, Any]:
    if isinstance(facts, Path):
        return json.loads(facts.read_text(encoding="utf-8"))
    return facts


def _lesson_plan_text(facts: dict[str, Any]) -> str:
    lesson_plan = facts.get("lesson_plan", {})
    # 原始 OCR 可能包含考官等第和考试日期，绝不能回退给评分模型。
    return str(lesson_plan.get("cleaned_text") or "")


_ADMIN_LINE = re.compile(
    r"报考类别|面试科目|面试考场|考试考场|考场号|考试日期|面试日期|考试时间|"
    r"面试时间|考官签字|主考官|考官等第|教师资格考试|教案设计|备课时间"
)


def _teaching_body_text(text: str) -> str:
    """Remove form/header lines while preserving short but substantive lesson text."""
    return "\n".join(
        line.strip()
        for line in str(text or "").splitlines()
        if line.strip() and not _ADMIN_LINE.search(line)
    ).strip()


def resolve_lesson_plan_input(
    facts: dict[str, Any] | Path, env_file: Path | None = None
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Return (readable|blank|unscored, resolved facts, retry usage).

    Existing substantive OCR is sent to Agent6 even when its confidence is low.
    If only administrative text remains, inspect original page images once with
    Qwen: confirm blank, recover handwriting, or leave the case unscored.
    """
    resolved = deepcopy(_load_facts(facts))
    lesson_plan = resolved.get("lesson_plan", {})
    body = _teaching_body_text(_lesson_plan_text(resolved))
    if body:
        lesson_plan["cleaned_text"] = body
        lesson_plan["input_resolution"] = {
            "status": "readable_ocr",
            "note": "存在可读教学正文；OCR置信度低本身不阻止评分。",
        }
        return "readable", resolved, {"calls": 0}

    pages = lesson_plan.get("pages", [])
    image_rows = [
        page for page in pages
        if isinstance(page, dict) and page.get("image") and Path(str(page["image"])).is_file()
    ]
    if not image_rows:
        lesson_plan["input_resolution"] = {
            "status": "ocr_unreadable",
            "note": "OCR中没有可读教学正文，且没有可用于重新识别的原始页图像。",
        }
        return "unscored", resolved, {"calls": 0}

    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            "请检查这些教案原始页。只判断并转写手写的教学设计正文，忽略表格、"
            "报考类别、考场、日期、考官信息等印刷或行政信息。不要推测、补写模糊文字。"
            "逐页输出JSON：pages数组，每项含page、status（blank/readable/unreadable）、"
            "transcription。没有手写教学正文为blank；有手写且能读出正文为readable；"
            "有手写但无法可靠转写为unreadable。"
        ),
    }]
    for page in image_rows:
        content.append({"type": "text", "text": f"原始教案第{page.get('page', '?')}页"})
        content.append({
            "type": "image_url",
            "image_url": {"url": file_as_data_url(str(page["image"]))},
        })
    try:
        retry, usage = call_qwen_json(
            "你是教案手写内容识别员。忠实识别图像，不评价教学质量，只输出合法JSON。",
            content,
            env_file,
        )
    except Exception as error:
        lesson_plan["input_resolution"] = {
            "status": "ocr_unreadable",
            "note": f"原始页重新识别未成功：{type(error).__name__}。",
        }
        return "unscored", resolved, {"calls": 1, "error": type(error).__name__}

    retry_pages = retry.get("pages", [])
    readable_text: list[str] = []
    statuses: list[str] = []
    for item in retry_pages if isinstance(retry_pages, list) else []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "unreadable")).lower()
        if status not in {"blank", "readable", "unreadable"}:
            status = "unreadable"
        statuses.append(status)
        if status == "readable":
            transcription = _teaching_body_text(str(item.get("transcription") or ""))
            if transcription:
                readable_text.append(transcription)

    if readable_text:
        recovered = "\n".join(readable_text)
        lesson_plan["cleaned_text"] = recovered
        lesson_plan["input_resolution"] = {
            "status": "readable_after_retry",
            "note": "原始页重新识别得到可读教学正文。",
        }
        return "readable", resolved, usage
    if len(statuses) == len(image_rows) and statuses and all(status == "blank" for status in statuses):
        lesson_plan["cleaned_text"] = ""
        lesson_plan["input_resolution"] = {
            "status": "blank",
            "note": "原始教案页未发现手写教学设计内容。",
        }
        return "blank", resolved, usage

    lesson_plan["input_resolution"] = {
        "status": "ocr_unreadable",
        "note": "原始页存在手写内容或无法确认，但重新识别仍未得到可读正文。",
    }
    return "unscored", resolved, usage


def blank_lesson_plan_score() -> dict[str, Any]:
    """A confirmed blank lesson plan receives zero without calling a scorer."""
    elements = AGENT6_RUBRIC["scoring"]["elements"]
    assessments = {
        item["id"]: {
            "score": 0.0,
            "reason": "原始教案只有表头或考生信息，没有教学设计内容。",
        }
        for item in elements
    }
    return {
        "status": "scored",
        "score": 0.0,
        "max_score": float(AGENT6_RUBRIC["scoring"]["max_score"]),
        "level": "差档",
        "element_assessment": assessments,
        "score_reason": "教案为空，未进入Agent6正常评分流程，按约定计0分。",
        "strengths": [],
        "weaknesses": [],
        "improvement_suggestions": [],
        "confidence": 1.0,
        "rubric_version": AGENT6_RUBRIC["rubric_version"],
        "input_resolution": {"status": "blank", "score_source": "blank_policy"},
    }


def build_evidence_prompt(facts: dict[str, Any]) -> str:
    items = "\n".join(
        f"{item['id']}. {item['name']}｜核心问题：{item['question']}｜重点看：{item['focus']}"
        for item in AGENT6_RUBRIC["evidence_criteria"]
    )
    rules = "\n".join(f"- {rule}" for rule in AGENT6_RUBRIC["evidence_rules"])
    return f"""你是教师资格证教案证据分析员。仅分析考生写出的教案，不分析现场试讲；此阶段不打分、不定档。

【已去除考官等第与考试日期的教案OCR】
{_lesson_plan_text(facts)}

【参考教材】未提供
【课程标准】未提供

判定原则：
{rules}

OCR边界：有连贯、可辨认的教学正文时，即使页级OCR置信度偏低，也照常提取和评分；只引用能读清的内容。乱码或存疑片段不得作为确定的史实错误、教学设计缺失或扣分依据。短文本不自动视为空白。

12项证据：
{items}

只输出合法JSON。顶层必须是 evidence_items 数组，恰好包含 id 1 到 12。每项字段为：
id、name、status（明确支持/部分支持/明确不足/无法判断）、evidence（文字数组）、missing_or_risk（文字数组）、confidence（0到1数字）。不要附加说明。"""


def extract(
    facts: dict[str, Any] | Path, env_file: Path | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    facts = _load_facts(facts)
    if not _lesson_plan_text(facts).strip():
        raise ValueError("Agent6 缺少已清洗的教案 OCR，不能使用可能含考官分数的原始文本")
    result, usage = call_json(SYSTEM_PROMPT, build_evidence_prompt(facts), env_file)
    items = result.get("evidence_items", [])
    if not isinstance(items, list) or sorted(item.get("id") for item in items if isinstance(item, dict)) != list(range(1, 13)):
        raise ValueError("Agent6 证据结果必须恰好包含 id 1–12")
    allowed = {"明确支持", "部分支持", "明确不足", "无法判断"}
    for item in items:
        if item.get("status") not in allowed:
            raise ValueError(f"Agent6 证据项{item.get('id')}状态无效：{item.get('status')}")
    return result, usage


def _filtered_scoring_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """按 v2.7 记录仅去除外部教材/课标缺席造成的风险项。"""
    filtered = deepcopy(evidence)
    phrases = AGENT6_RUBRIC["external_absence_phrases"]
    for item in filtered.get("evidence_items", []):
        item["missing_or_risk"] = [
            risk for risk in item.get("missing_or_risk", [])
            if not any(phrase in str(risk) for phrase in phrases)
        ]
    return filtered


def build_score_prompt(evidence: dict[str, Any]) -> str:
    scoring = AGENT6_RUBRIC["scoring"]
    guidance = "\n".join(
        f"{item['name']}（满分{item['max_score']}）：{item['guidance']}"
        for item in scoring["elements"]
    )
    anchors = "\n\n".join(
        f"{item['name']}（{item['max_score']}分）\n" + "\n".join(
            f"- {level['score_range'][0]}—{level['score_range'][1]}：{level['description']}"
            for level in item["levels"]
        )
        for item in scoring["elements"]
    )
    rules = "\n".join(f"- {rule}" for rule in scoring["rules"])
    return f"""你是高中历史教师资格证教案评分员。只评价课前教学设计，不评价试讲现场。本实验没有提供外部教材、课标和教师用书摘录；它们的缺席不是考生缺点，也不能声称已核对教案与它们一致。只依据教案内部可见内容和证据包评分。

【教案的12项证据；状态只是线索，不逐项加分】
{json.dumps(_filtered_scoring_evidence(evidence), ensure_ascii=False, indent=2)}

{scoring['prelude']}

【三个测评要素的判断重点】
{guidance}

【三个要素分别使用的区间锚点；先判核心功能所处区间，再按证据质量确定区间内分数】
{anchors}

区间使用规则：{scoring['interval_rules']}

评分纪律：
{rules}

只输出合法JSON对象，不附加文字。必须包含：element_assessment对象，其content_alignment、objectives_difficulties、student_method三个键分别含score（数字）与reason（简短文字）；score（上述三项分数之和，数字）；level（对应档位文字）；score_reason（说明分数的关键取舍）；strengths、weaknesses、improvement_suggestions（文字数组，建议最多3条）；confidence（0至1数字）。不要使用任何固定示例分数。"""


def score(
    evidence: dict[str, Any], env_file: Path | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    result, usage = call_json(SCORING_SYSTEM_PROMPT, build_score_prompt(evidence), env_file)
    assessments = result.get("element_assessment", {})
    total = 0.0
    for element in AGENT6_RUBRIC["scoring"]["elements"]:
        item = assessments.get(element["id"])
        if not isinstance(item, dict) or "score" not in item:
            raise ValueError(f"Agent6 缺少评分要素：{element['id']}")
        value = float(item["score"])
        if not 0 <= value <= float(element["max_score"]):
            raise ValueError(f"Agent6 {element['id']} 分数越界：{value}")
        if abs(value * 10 - round(value * 10)) > 1e-6:
            raise ValueError(f"Agent6 {element['id']} 分数必须至多一位小数：{value}")
        total += value
    result["score"] = round(total, 1)
    result["level"] = "优档" if total >= 9 else "中档" if total >= 6 else "差档"
    result["max_score"] = float(AGENT6_RUBRIC["scoring"]["max_score"])
    result["rubric_version"] = AGENT6_RUBRIC["rubric_version"]
    return result, usage
