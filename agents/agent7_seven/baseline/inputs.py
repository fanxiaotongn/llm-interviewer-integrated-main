"""Read-only, whitelisted inputs. Never send manifest scores to a model."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path


class InputError(ValueError):
    pass


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) or ".." in value:
        raise InputError("考生编号只能包含字母、数字、下划线、短横线和小数点")
    return value


def finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def question_view(manifest: dict) -> dict:
    source = manifest.get("question")
    if not isinstance(source, dict):
        raise InputError("manifest.json 缺少结构化question")
    title, text, requirements = (source.get(key) for key in ("title", "text", "requirements"))
    if not all(isinstance(value, str) and value.strip() for value in (title, text)):
        raise InputError("question.title/text 必须是非空字符串")
    if not isinstance(requirements, list) or not requirements or any(
        not isinstance(row, str) or not row.strip() for row in requirements
    ):
        raise InputError("question.requirements 必须是非空字符串列表")
    sidebar = source.get("sidebar") or {}
    if not isinstance(sidebar, dict):
        raise InputError("question.sidebar 必须是对象")
    return {
        "title": title, "text": text,
        "requirements": [{"id": f"R{index:02d}", "text": row}
                         for index, row in enumerate(requirements, 1)],
        "sidebar": {key: sidebar[key] for key in ("title", "text") if isinstance(sidebar.get(key), str)},
        **{key: source[key] for key in ("subject", "grade", "chapter") if isinstance(source.get(key), str)},
    }


def transcript_view(facts: dict, stage: str) -> list[dict]:
    boundaries = facts.get("stages", {}).get("items", {}).get(stage, {})
    if stage == "teaching":
        boundaries = facts.get("teaching_stage") or boundaries
    start, end = boundaries.get("start"), boundaries.get("end")
    rows = []
    aliases = {"teaching_demo": "teaching", "defense_qa": "defense"}
    for item in facts.get("transcript", {}).get("items", []):
        if not isinstance(item, dict) or not str(item.get("text") or "").strip():
            continue
        item_stage = aliases.get(item.get("stage"), item.get("stage"))
        at, until = item.get("start"), item.get("end")
        in_range = finite(start) and finite(end) and finite(at) and start <= at < end
        if item_stage != stage and not (not item_stage and in_range):
            continue
        if not finite(at) or not finite(until) or until < at:
            raise InputError(f"{stage}转写存在无效起止时间")
        rows.append({
            "source_index": item.get("index"), "start": at, "end": until,
            "text": str(item["text"]), "speaker": item.get("speaker"),
            "role": item.get("role") if item.get("role") in {"candidate", "interviewer"} else None,
        })
    rows.sort(key=lambda row: (row["start"], row["end"]))
    prefix = "T" if stage == "teaching" else "D"
    return [{"id": f"{prefix}{index:04d}", **row} for index, row in enumerate(rows, 1)]


def load_inputs(facts_path: Path, data_root: Path) -> tuple[dict, dict]:
    candidate_id = safe_id(facts_path.parent.parent.name)
    manifest_path = data_root / candidate_id / "manifest.json"
    if not manifest_path.is_file():
        raise InputError(f"缺少题目来源：{manifest_path}")
    facts, manifest = read_json(facts_path), read_json(manifest_path)
    if facts.get("candidate", {}).get("candidate_id") != candidate_id:
        raise InputError("facts考生编号与目录不一致")
    if facts.get("events", {}).get("status") != "formal" or facts.get("quality", {}).get("status") != "passed":
        raise InputError("facts未通过正式事件及质量验收；不把缺片当考生表现")
    teaching = transcript_view(facts, "teaching")
    if not teaching:
        raise InputError("缺少试讲转写")
    stage = facts.get("teaching_stage") or {}
    if not all(finite(stage.get(key)) for key in ("start", "end", "duration")) or stage["end"] <= stage["start"]:
        raise InputError("缺少有效试讲边界或时长")
    if abs(stage["end"] - stage["start"] - stage["duration"]) > 0.1:
        raise InputError("试讲起止时间与时长冲突")
    outside = [row for row in teaching if row["start"] < stage["start"] - 0.2 or row["start"] >= stage["end"]]
    if outside:
        raise InputError("试讲stage标记与阶段边界冲突")
    defense = transcript_view(facts, "defense")
    context = {
        "candidate_id": candidate_id, "question": question_view(manifest),
        "teaching_stage": {key: stage.get(key) for key in ("start", "end", "duration")},
        "teaching": teaching, "defense": defense,
        "events": [{key: row.get(key) for key in ("event_id", "unit_id", "type", "start", "end")}
                   for row in facts.get("events", {}).get("items", []) if isinstance(row, dict)],
        "input_limitations": [] if defense else ["缺少可用考后答辩，不自动扣分；知识补救复核受限"],
    }
    provenance = {
        "facts": {"path": str(facts_path.resolve()), "sha256": digest(facts_path)},
        "manifest": {"path": str(manifest_path.resolve()), "sha256": digest(manifest_path)},
        "examiner_scores_excluded_from_model_inputs": True,
    }
    return context, {"facts": facts, "provenance": provenance, "asset_root": facts_path.parent.parent}


def reference_index(context: dict, knowledge: dict) -> dict[str, str]:
    question = context["question"]
    refs = {"QTEXT": question["text"], "QSIDEBAR": question.get("sidebar", {}).get("text", "")}
    for row in knowledge.get("references", []):
        if not isinstance(row, dict) or not isinstance(row.get("ref_id"), str) or not isinstance(row.get("content"), str):
            raise InputError("知识参考结构无效")
        if row["ref_id"] in refs:
            raise InputError("知识参考编号重复")
        refs[row["ref_id"]] = row["content"]
    return refs


def examiner_reference(manifest_path: Path) -> dict:
    """Read only after scoring; never pass the returned label back to any model."""
    rows = [row for row in read_json(manifest_path).get("scores", []) if row.get("item") == "教学实施"]
    if not rows:
        return {"raw": None, "weighted": None}
    row = rows[0]
    raw = row.get("examiner_score")
    if not finite(raw) or not 0 <= raw <= 10:
        raise InputError("考官教学实施原始分无效")
    weight = row.get("weight", 3.5)
    if not finite(weight) or abs(weight - 3.5) > 1e-6:
        raise InputError("考官教学实施权重不是3.5，不能直接比较35分制")
    weighted = round(raw * 3.5, 2)
    if row.get("weighted_score") is not None and abs(float(row["weighted_score"]) - weighted) > 0.02:
        raise InputError("考官加权分与原始分冲突")
    return {"raw": raw, "weighted": weighted, "weight": 3.5}
