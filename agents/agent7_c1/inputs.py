"""Safe question and classroom context for production C1; no filesystem guessing."""

import hashlib
import json
import math

from preprocessing.question import question_fields


def question_view(source):
    question = question_fields(source)
    for key in ("title", "text"):
        if not question.get(key, "").strip():
            raise ValueError(f"C1缺少题目{key}；请传入manifest.question，不从试讲反推题目")
    requirements = question.get("requirements")
    if not isinstance(requirements, list) or not requirements or any(
        not isinstance(row, str) or not row.strip() for row in requirements
    ):
        raise ValueError("C1缺少有效基本要求question.requirements（非空字符串列表）")
    question["requirements"] = [
        {"id": f"R{index:02d}", "text": text}
        for index, text in enumerate(requirements, 1)
    ]
    question.setdefault("sidebar", {})
    return question


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def build_context(facts):
    question = question_view(facts.get("question"))
    stage = facts.get("teaching_stage") or {}
    start, end = stage.get("start"), stage.get("end")
    if not (_finite(start) and _finite(end) and end > start):
        raise ValueError("C1缺少有效试讲阶段边界")
    rows = []
    for item in facts.get("transcript", {}).get("items", []):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
            continue
        tag = item.get("stage")
        at, until = item.get("start"), item.get("end")
        if tag not in ("teaching", "teaching_demo") and not (
            not tag and _finite(at) and start <= at < end
        ):
            continue
        if not (_finite(at) and _finite(until) and until >= at and start - 0.2 <= at < end):
            raise ValueError("C1试讲转写时间无效或与阶段边界冲突")
        if item.get("role") == "interviewer":
            continue
        rows.append({"start": at, "end": until, "text": item["text"]})
    rows.sort(key=lambda row: (row["start"], row["end"]))
    if not rows:
        raise ValueError("C1缺少可用试讲原话")
    teaching = [{"id": f"T{index:04d}", **row} for index, row in enumerate(rows, 1)]
    # C1 never uses defense as delivered classroom content. No speaker reclassification call.
    return {"question": question, "teaching": teaching, "defense": []}


def context_digest(context):
    return hashlib.sha256(json.dumps(context, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
