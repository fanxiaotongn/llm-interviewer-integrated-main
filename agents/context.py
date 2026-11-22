"""把 facts.json 渲染成各 Agent 需要的简洁输入。"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _transcript_by_index(facts: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {
        int(item["index"]): item
        for item in facts.get("transcript", {}).get("items", [])
        if item.get("index") is not None
    }


def render_timeline_text(facts: dict[str, Any], *, include_measurements: bool = True) -> str:
    """生成带时间戳教学实录；Agent7 可排除由言语指标组成的汇总。"""
    transcript = _transcript_by_index(facts)
    lines: list[str] = []
    units = facts.get("teaching_units", {}).get("items", [])
    events = facts.get("events", {}).get("items", [])
    events_by_unit: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        events_by_unit.setdefault(str(event.get("unit_id")), []).append(event)
    for unit in units:
        unit_id = str(unit.get("unit_id"))
        lines.append(
            f"\n【教学组织单元 {unit_id}｜{unit.get('title', '')}｜"
            f"{float(unit.get('start', 0)):.2f}–{float(unit.get('end', 0)):.2f}】"
        )
        for event in events_by_unit.get(unit_id, []):
            lines.append(
                f"【教学事件 {event.get('event_id')}｜{event.get('type')}｜"
                f"{float(event.get('start', 0)):.2f}–{float(event.get('end', 0)):.2f}】"
            )
            for index in event.get("transcript_item_indices", []):
                item = transcript.get(int(index))
                if item and item.get("usable_for_scoring") is not False:
                    lines.append(f"[{float(item['start']):.2f}] {item.get('text', '')}")
    if include_measurements:
        speech = facts.get("measurements", {}).get("speech", {})
        teaching = facts.get("measurements", {}).get("teaching", {})
        lines.extend([
            "\n【客观测量】",
            f"总字符速率：{speech.get('characters_per_minute', 'unknown')} 字符/分钟",
            f"填充词：{speech.get('filler_count', 'unknown')} 次；"
            f"{speech.get('filler_per_minute', 'unknown')} 次/分钟",
            f"句间停顿≥0.5秒：{speech.get('pause_count_ge_0_5s', 'unknown')} 次；"
            f"最长停顿：{speech.get('max_pause', 'unknown')} 秒",
            f"提问次数：{teaching.get('question_count', 'unknown')}；"
            f"提问后等待≥3秒：{teaching.get('question_wait_ge_3s', 'unknown')} 次",
        ])
    return "\n".join(lines).strip()


def build_multimodal_inputs(facts: dict[str, Any], module: str) -> dict[str, Any]:
    """生成 Agent3/4 的媒体输入清单，不调用多模态模型。"""
    units = facts.get("teaching_units", {}).get("items", [])
    asset_root = facts.get("_asset_root")

    def resolve_asset(value: str | None) -> str | None:
        if not value:
            return None
        path = Path(value)
        if not path.is_absolute() and asset_root:
            path = Path(asset_root) / path
        return str(path)

    rows = []
    for unit in units:
        assets = unit.get("assets", {})
        row = {
            "unit_id": unit.get("unit_id"),
            "title": unit.get("title", ""),
            "start": unit.get("start"),
            "end": unit.get("end"),
        }
        if module == "appearance":
            row["video"] = resolve_asset(assets.get("video"))
            row["frames"] = [
                {**frame, "path": resolve_asset(frame.get("path"))}
                if isinstance(frame, dict) else resolve_asset(frame)
                for frame in assets.get("frames", [])
            ]
        elif module == "verbal":
            row["audio"] = resolve_asset(assets.get("audio"))
            row["transcript"] = _unit_transcript(facts, str(unit.get("unit_id")))
            row["measurements"] = next(
                (
                    measurement
                    for measurement in facts.get("measurements", {}).get("teaching", {}).get("unit_measurements", [])
                    if str(measurement.get("unit_id")) == str(unit.get("unit_id"))
                ),
                {},
            )
        rows.append(row)
    return {"module": module, "units": rows}


def _unit_transcript(facts: dict[str, Any], unit_id: str) -> list[dict[str, Any]]:
    transcript = _transcript_by_index(facts)
    indices = [
        index
        for event in facts.get("events", {}).get("items", [])
        if str(event.get("unit_id")) == unit_id
        for index in event.get("transcript_item_indices", [])
    ]
    return [transcript[index] for index in indices if int(index) in transcript]


def facts_to_interview_segments(facts: dict[str, Any]) -> list[dict[str, Any]]:
    """把统一 facts 转成 Agent1/2/5 实验代码使用的标准片段视图。

    只在内存中适配，不生成第二份转写 JSON。时间仍保持全视频绝对时间。
    """

    stage_rows = facts.get("stages", {}).get("items", {})
    if not isinstance(stage_rows, dict):
        stage_rows = {}
    result = []
    for item in facts.get("transcript", {}).get("items", []):
        if item.get("usable_for_scoring") is False:
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        stage = item.get("stage")
        if not stage:
            for name, boundary in stage_rows.items():
                if boundary.get("start", 0) <= start < boundary.get("end", 0):
                    stage = name
                    break
        result.append(
            {
                "index": item.get("index"),
                "start": start,
                "end": end,
                "text": str(item.get("text", "")),
                "speaker": item.get("speaker"),
                "role": item.get("role"),
                "stage": stage,
            }
        )
    return result


def build_text_dimension_context(facts: dict[str, Any]) -> dict[str, Any]:
    """构造 Agent1/2/5 共用的文本维度输入，不携带视频资产。"""

    segments = facts_to_interview_segments(facts)
    by_stage: dict[str, list[dict[str, Any]]] = {
        "structured_qa": [],
        "teaching": [],
        "defense": [],
    }
    for segment in segments:
        stage = segment.get("stage")
        if stage in by_stage:
            by_stage[stage].append(segment)
    return {
        "candidate": facts.get("candidate", {}),
        "stages": facts.get("stages", {}),
        "segments": segments,
        "by_stage": by_stage,
        "teaching_units": facts.get("teaching_units", {}),
        "events": facts.get("events", {}),
        "measurements": {
            "speech": facts.get("measurements", {}).get("speech", {}),
            "teaching": facts.get("measurements", {}).get("teaching", {}),
            "audio": facts.get("measurements", {}).get("audio", {}),
            "psychological_assistive": facts.get("measurements", {}).get(
                "psychological_assistive", {}
            ),
        },
    }


def validate_text_stage_coverage(facts: dict[str, Any]) -> dict[str, int]:
    """在调用 Agent1/2/5 前检查三阶段转写是否真的进入 facts。"""
    stages = facts.get("stages", {}).get("items", {})
    if not isinstance(stages, dict) or not stages:
        raise ValueError("facts 缺少面试阶段边界；请重新运行预处理。")
    counts = {stage: 0 for stage in ("structured_qa", "teaching", "defense")}
    missing_boundaries = [stage for stage in counts if stage not in stages]
    if missing_boundaries:
        raise ValueError(
            "facts 缺少面试阶段边界：" + ", ".join(missing_boundaries)
            + "；请检查原始数据并重新运行预处理。"
        )
    for segment in facts_to_interview_segments(facts):
        stage = segment.get("stage")
        if stage in counts and segment["text"].strip():
            counts[stage] += 1
    missing = [stage for stage in counts if counts[stage] == 0]
    if missing:
        raise ValueError(
            "facts 缺少阶段转写片段：" + ", ".join(missing)
            + "；请检查原始转写并重新运行预处理，勿使用旧版 facts.json 评分。"
        )
    return counts

