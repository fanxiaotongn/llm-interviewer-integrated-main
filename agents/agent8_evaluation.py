"""Agent8：教学评价文本证据提取。

第一阶段只定位提问、反馈、过程性评价和总结性评价证据。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config.rubrics.loader import load_rubric
from agents.deepseek_client import call_json
from agents.context import render_timeline_text
from scoring.agent_scorer import score_module


SYSTEM_PROMPT = """你是教师资格面试的教学评价证据提取 Agent。
你只依据带时间戳的转写、教学事件和客观测量提取评价行为证据。
不要评分，不要把普通讲授自动当成评价，不要猜测学生真实反应。
所有证据必须带 event_id 或 unit_id、绝对时间段和原文引用。
输出必须是严格 JSON。"""


EVALUATE_SYSTEM_PROMPT = """你是中学教师资格面试教学评价评分员。
请严格先依据无生试讲原话分析证据，再按区间评分；只输出合法 JSON，不输出 Markdown。
没有真实学生回答不等于没有评价证据，教师对预设学生的提问、模拟回应、反馈和追问均可作为证据。
不得虚构学生回答、教材内容或课后反思；提问次数、等待秒数不能自动扣分或封顶。"""
RUBRIC = load_rubric("teaching_evaluation")


def build_prompt(facts: dict[str, Any]) -> str:
    schema = {
        "module": "teaching_evaluation",
        "evidence": [
            {
                "area": "questioning|formative_feedback|follow_up|correction|summary_evaluation|homework_or_transfer",
                "status": "positive|negative|insufficient",
                "unit_id": "unit_001",
                "event_ids": ["event_001"],
                "start": 0.0,
                "end": 0.0,
                "quote": "不超过80字的原文引用",
                "description": "可核查的评价行为事实",
                "confidence": 0.0,
            }
        ],
        "summary": "不评分，只总结评价证据覆盖情况",
    }
    return f"""请提取试讲中的教学评价证据。

证据标准：
{json.dumps(RUBRIC['evidence_criteria'], ensure_ascii=False, indent=2)}

重点关注：教师是否提问、是否等待、是否回应或反馈学生回答、反馈是否具体、是否追问或纠偏、
是否有课堂总结、目标回顾、作业迁移。教师单纯讲授知识不能直接算作教学评价。
没有充分证据时使用 insufficient，不要编造学生回答或学习效果。

只输出以下 JSON 结构：
{json.dumps(schema, ensure_ascii=False, indent=2)}

带时间戳的试讲实录：
{render_timeline_text(facts)}"""


def extract(facts: dict[str, Any] | Path, env_file: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(facts, Path):
        facts = json.loads(facts.read_text(encoding="utf-8"))
    return call_json(SYSTEM_PROMPT, build_prompt(facts), env_file)


def score(evidence: list[dict[str, Any]], env_file: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """根据 Agent8 已提取的教学评价证据评分。"""
    return score_module("teaching_evaluation", evidence, env_file)


def evaluate(facts: dict[str, Any] | Path, env_file: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """一次 DeepSeek 调用完成 Agent8 两个维度的证据提取与区间评分。"""
    if isinstance(facts, Path):
        facts = json.loads(facts.read_text(encoding="utf-8"))
    dimensions = {item["id"]: item for item in RUBRIC["scoring"]["dimensions"]}
    bands = "|".join(item["band"] for item in dimensions["process_evaluation"]["levels"])
    schema = {
        "process_evaluation": {
            "evidence": [{"time": "", "quote": "转录中的连续原话", "interpretation": ""}],
            "limitation": "",
            "band": bands,
            "score": 0.0,
            "reason": "",
        },
        "effect_evaluation": {
            "evidence": [{"time": "", "quote": "转录中的连续原话", "interpretation": ""}],
            "limitation": "",
            "band": bands,
            "score": 0.0,
            "reason": "",
        },
        "improvement_suggestions": [],
        "confidence": 0.0,
    }
    user = f"""请只依据下面带时间戳的无生试讲实录完成教学评价。

任务顺序：先分别找过程性评价、教学效果评价的现场证据及局限；再判断每个维度的区间；最后在区间内给出一位小数的分数。不要逐项勾选旧版10个细项，不要直接输出总分。

【结构化评分标准】
{json.dumps(RUBRIC['scoring'], ensure_ascii=False, indent=2)}

输出结构必须严格为：
{json.dumps(schema, ensure_ascii=False, indent=2)}

带时间戳的试讲实录：
{render_timeline_text(facts)}"""
    result, usage = call_json(EVALUATE_SYSTEM_PROMPT, user, env_file)
    for dimension_id, criterion in dimensions.items():
        row = result.get(dimension_id)
        if not isinstance(row, dict):
            raise ValueError(f"Agent8 缺少评分维度：{dimension_id}")
        score = float(row["score"])
        if not 0 <= score <= float(criterion["max_score"]):
            raise ValueError(f"Agent8 {dimension_id} 分数越界：{score}")
        band = next(
            (level["band"] for level in criterion["levels"]
             if level["score_range"][0] - 1e-6 <= score <= level["score_range"][1] + 1e-6),
            None,
        )
        if band is None:
            raise ValueError(f"Agent8 {dimension_id} 分数未落入评分区间：{score}")
        row["band"] = band
    return result, usage

