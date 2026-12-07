"""预处理主流程。

按阶段组织，而不是把每个声学指标拆成单独文件，便于阅读和后续替换真实数据适配。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any
from copy import deepcopy

from workflow.state import CandidateRecord, EventAsset
from preprocessing.repository import CandidateFileRepository
from preprocessing.question import question_fields
from preprocessing.psych_audio import build_psych_audio_measurements


def validate_dataset(repository: CandidateFileRepository) -> dict[str, Any]:
    """检查数据集目录和最小考生入口，不猜测未知文件格式。"""
    report: dict[str, Any] = {
        "data_root": str(repository.data_root),
        "candidate_count": 0,
        "candidates": [],
        "warnings": [],
    }
    ids = repository.list_candidate_ids()
    report["candidate_count"] = len(ids)
    for candidate_id in ids:
        root = repository.data_root / candidate_id
        has_manifest = (root / "manifest.json").exists()
        has_candidate_json = (root / "candidate.json").exists()
        item = {
            "candidate_id": candidate_id,
            "has_manifest": has_manifest,
            "has_candidate_json": has_candidate_json,
        }
        if not (has_manifest or has_candidate_json):
            item["warning"] = "manifest.json and candidate.json are both missing"
        report["candidates"].append(item)
    if not ids:
        report["warnings"].append("no candidate directories found")
    return report


def normalize_candidate(candidate: CandidateRecord) -> dict[str, Any]:
    """把 CandidateRecord 转成可保存、可审计的标准摘要。"""
    return {
        "candidate_id": candidate.candidate_id,
        "root": str(candidate.root),
        "videos": {
            stage: {
                "path": str(record.path) if record.path else None,
                "transcript_path": str(record.transcript_path) if record.transcript_path else None,
            }
            for stage, record in candidate.videos.items()
        },
        "exam_question": candidate.exam_question,
        "lesson_plan": candidate.lesson_plan,
        "reference_scores": {
            "dimensions": candidate.reference_scores.dimensions,
            "total": candidate.reference_scores.total,
        },
        "metadata": candidate.metadata,
    }


def load_timestamped_transcript(candidate: CandidateRecord) -> list[dict[str, Any]]:
    """读取当前数据集的讯飞转换结果：[{start, end, text, speaker}, ...]。"""
    path = candidate.root / "transcripts" / "transcript.xfyun.json"
    if not path.exists():
        return []
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        return []
    rows = []
    for index, row in enumerate(value):
        if not isinstance(row, dict):
            continue
        try:
            start = float(row["start"])
            end = float(row["end"])
        except (KeyError, TypeError, ValueError):
            continue
        rows.append({
            "index": index,
            "start": start,
            "end": end,
            "text": str(row.get("text", "")),
            "speaker": str(row.get("speaker", "")),
            **({"role": row["role"]} if row.get("role") in {"candidate", "interviewer"} else {}),
        })
    return rows


def load_stage_boundaries(candidate: CandidateRecord) -> dict[str, Any]:
    """读取已完成的三阶段切分，不把阶段误当成教学事件。"""
    path = candidate.root / "others" / "segments.json"
    if not path.exists():
        return {"segments": []}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {"segments": []}


def build_interview_transcript(
    candidate: CandidateRecord, stage_facts: dict[str, Any]
) -> list[dict[str, Any]]:
    """保留三阶段的带时间戳转写，供文本评分 Agent 使用。

    教学事件仍由 build_teaching_timeline 单独截取试讲；跨阶段片段按
    与各阶段重叠最长的区间归属，避免同一 index 被重复送入角色识别。
    """
    boundaries = stage_facts.get("items", {})
    stages = ("structured_qa", "teaching", "defense")
    items: list[dict[str, Any]] = []
    for row in load_timestamped_transcript(candidate):
        matches = []
        for stage in stages:
            boundary = boundaries.get(stage)
            if not boundary:
                continue
            start = max(row["start"], float(boundary["start"]))
            end = min(row["end"], float(boundary["end"]))
            if end > start:
                matches.append((end - start, stage, start, end))
        if not matches:
            continue
        _, stage, start, end = max(matches, key=lambda match: match[0])
        item = dict(row)
        item.update({
            "start": start,
            "end": end,
            "stage": stage,
            "boundary_clipped": start != row["start"] or end != row["end"],
        })
        items.append(item)
    return items


def build_teaching_timeline(candidate: CandidateRecord) -> dict[str, Any]:
    """截取试讲区间的时间戳转写，保留全视频绝对时间。

    当前样本只有三阶段边界；这里不会把整段试讲伪装成多个教学事件。
    """
    boundaries = load_stage_boundaries(candidate)
    teaching = next(
        (row for row in boundaries.get("segments", []) if row.get("name") == "part2_teaching_demo"),
        None,
    )
    transcript = load_timestamped_transcript(candidate)
    if not teaching:
        return {"status": "missing_teaching_boundary", "items": [], "event_ready": False}
    start = float(teaching["start"])
    end = float(teaching["end"])
    items = []
    for row in transcript:
        if row["end"] <= start or row["start"] >= end:
            continue
        clipped = dict(row)
        clipped["start"] = max(row["start"], start)
        clipped["end"] = min(row["end"], end)
        clipped["boundary_clipped"] = clipped["start"] != row["start"] or clipped["end"] != row["end"]
        items.append(clipped)
    return {
        "status": "stage_only",
        "event_ready": False,
        "stage": {
            "stage_id": "stage_02",
            "stage_name": "teaching_demo",
            "start": start,
            "end": end,
            "duration": end - start,
        },
        "items": items,
        "notes": [
            "当前已有试讲阶段边界，但尚未生成试讲内部教学事件。",
            "所有时间均为全场视频绝对时间。",
        ],
    }


EVENT_TYPES = (
    "opening",
    "lecture_explanation",
    "question_interaction",
    "feedback_response",
    "resource_demonstration",
    "board_writing",
    "activity_instruction",
    "summary_closure",
)

EVENT_SEGMENTATION_VERSION = "teaching_events_v1_20261207"
EVENT_SCOPES = ("instructional", "exam_management", "mixed", "unclear")
PHASE_TYPES = (
    "question", "response", "wait", "feedback", "lecture", "summary", "board",
    "resource", "activity", "homework", "opening", "management",
)

EVENT_HINTS = (
    ("opening", ("同学们好", "大家好", "上课", "今天我们")),
    ("feedback_response", ("回答得", "说得很好", "非常棒", "很好", "不错")),
    ("board_writing", ("板书", "黑板", "写一下")),
    ("resource_demonstration", ("请看图片", "看这张", "PPT", "材料")),
    ("activity_instruction", ("请同学们", "大家讨论", "小组", "阅读", "完成练习")),
    ("summary_closure", ("总结", "回顾", "最后", "今天学了", "作业")),
    ("question_interaction", ("？", "吗", "呢", "为什么", "怎么", "思考一下", "谁来回答")),
)


def _event_type(text: str) -> str:
    scores = {event_type: sum(text.count(word) for word in words) for event_type, words in EVENT_HINTS}
    scores = {key: value for key, value in scores.items() if value}
    return max(scores, key=scores.get) if scores else "lecture_explanation"


def build_teaching_event_draft(
    candidate: CandidateRecord,
    sentence_gap_seconds: float = 2.0,
    min_event_seconds: float = 6.0,
) -> dict[str, Any]:
    """基于句间时间间隔生成试讲内部事件初稿。

    这是可批量运行的本地初稿，不宣称等同于最终语义事件；后续可用 LLM 对 draft 做归并和复核。
    """
    timeline = build_teaching_timeline(candidate)
    items = timeline.get("items", [])
    if not items or "stage" not in timeline:
        return {"metadata": {"method": "rule_draft", "event_count": 0}, "events": [], "warnings": timeline.get("notes", [])}

    chunks: list[list[dict[str, Any]]] = [[]]
    for item in items:
        if chunks[-1] and item["start"] - chunks[-1][-1]["end"] >= sentence_gap_seconds:
            chunks.append([])
        chunks[-1].append(item)
    chunks = [chunk for chunk in chunks if chunk]

    merged: list[list[dict[str, Any]]] = []
    for chunk in chunks:
        duration = chunk[-1]["end"] - chunk[0]["start"]
        if merged and duration < min_event_seconds:
            merged[-1].extend(chunk)
        else:
            merged.append(chunk)

    events = []
    for index, chunk in enumerate(merged):
        text = "".join(row["text"] for row in chunk)
        events.append({
            "event_id": f"event_{index:03d}",
            "event_type": _event_type(text),
            "title": _event_type(text),
            "start": round(chunk[0]["start"], 3),
            "end": round(chunk[-1]["end"], 3),
            "duration": round(chunk[-1]["end"] - chunk[0]["start"], 3),
            "transcript": text,
            "transcript_items": chunk,
            "method": "rule_draft",
        })
    return {
        "metadata": {
            "method": "rule_draft",
            "event_count": len(events),
            "source_stage": "stage_02_teaching_demo",
            "absolute_time": True,
        },
        "events": events,
        "warnings": ["事件类型和边界为本地规则初稿，尚未经过语义归并复核。"],
    }


def build_semantic_segmentation_prompt(draft: dict[str, Any]) -> dict[str, Any]:
    """为教学事件语义归并生成可审计的 Prompt，不直接调用模型。"""
    items_by_index = {}
    for event in draft.get("events", []):
        for item in event.get("transcript_items", []):
            source = {"item_index": item["index"], "start": item["start"],
                      "end": item["end"], "text": item["text"]}
            for key in ("speaker", "boundary_clipped"):
                if key in item:
                    source[key] = item[key]
            if item.get("role") in ("candidate", "interviewer"):
                source["role"] = item["role"]
            if source["item_index"] in items_by_index:
                raise ValueError("duplicate source index in segmentation draft")
            items_by_index[source["item_index"]] = source
    source_items = sorted(items_by_index.values(), key=lambda item: (item["start"], item["end"]))
    output_schema = {
        "events": [
            {
                "start": 0.0,
                "end": 0.0,
                "event_type": "opening|lecture_explanation|question_interaction|feedback_response|resource_demonstration|board_writing|activity_instruction|summary_closure",
                "title": "简短事件标题",
                "unit_id": "unit_001",
                "unit_title": "导入与问题引领",
                "unit_type": "opening|content_exploration|practice_interaction|summary|homework|other",
                "item_indices": [30, 31],
                "scope": "instructional|exam_management|mixed|unclear",
                "phases": [
                    {"type": "|".join(PHASE_TYPES), "item_indices": [30], "notes": "实际行为或复合功能"}
                ],
                "notes": "归并或拆分依据",
            }
        ]
    }
    system = (
        "你是教师资格面试试讲视频的教学语义事件划分器。"
        "你只能依据带时间的转写进行事件归并或拆分，不评价教学质量。"
        "每个细粒度事件必须携带所属教学组织单元的信息。"
        "输出必须是严格合法 JSON。"
    )
    instruction = (Path(__file__).parent / "prompts" / "teaching_event_segmentation.md").read_text(encoding="utf-8")
    user = (instruction + "\n\n事件类型只能使用：\n" + json.dumps(EVENT_TYPES, ensure_ascii=False)
            + "\n\n输出结构（枚举选一个值；不输出phase时间）：\n" + json.dumps(output_schema, ensure_ascii=False, indent=2)
            + "\n\n完整原始转写片段（已移除规则初稿分组与类型提示，请独立建立语义边界）：\n"
            + json.dumps(source_items, ensure_ascii=False, indent=2))
    fingerprint = lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
    return {"system": system, "user": user, "metadata": {
        "standard_version": EVENT_SEGMENTATION_VERSION,
        "instruction_sha256": fingerprint(instruction),
        "source_sha256": fingerprint(json.dumps(source_items, ensure_ascii=False, sort_keys=True)),
        "prompt_sha256": fingerprint(json.dumps({"system": system, "user": user}, ensure_ascii=False, sort_keys=True)),
    }}


def _run_media_command(command: list[str]) -> None:
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode:
        raise RuntimeError(f"media command failed: {' '.join(command)}\n{completed.stderr[-2000:]}")


def build_event_assets(
    candidate: CandidateRecord,
    events: list[dict[str, Any]],
    output_dir: Path,
    max_keyframes: int = 6,
) -> dict[str, Any]:
    """根据绝对时间切出事件视频、音频和关键帧。需要 ffmpeg/ffprobe。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found in PATH")
    # 事件时间统一使用全场视频绝对时间，因此切片源必须是 full video，
    # 不能直接把绝对秒数传给仅有 734 秒的 teaching_demo 子片段。
    video = candidate.videos.get("full")
    if not video or not video.path or not video.path.exists():
        raise FileNotFoundError("teaching video stage_02 was not found")

    output_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for event in events:
        event_dir = output_dir / event["event_id"]
        frames_dir = event_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        start, end = float(event["start"]), float(event["end"])
        duration = end - start
        video_path = event_dir / "video.mp4"
        audio_path = event_dir / "audio.wav"
        _run_media_command([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video.path), "-t", f"{duration:.3f}", "-c", "copy", "-movflags", "+faststart", str(video_path)])
        _run_media_command([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video.path), "-t", f"{duration:.3f}", "-vn", "-ac", "1", "-ar", "16000", str(audio_path)])
        count = min(max_keyframes, 3)
        timestamps = [start + duration * ratio for ratio in (0.1, 0.5, 0.9)][:count]
        frames = []
        for frame_index, timestamp in enumerate(timestamps, start=1):
            frame_path = frames_dir / f"frame_{frame_index:02d}_{timestamp:.3f}.jpg"
            _run_media_command([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{timestamp:.3f}", "-i", str(video.path),
                "-frames:v", "1", "-vf", "format=yuvj420p", str(frame_path),
            ])
            frames.append({"timestamp": round(timestamp, 3), "path": str(frame_path.resolve())})
        cards.append({
            **event,
            "assets": {"video": str(video_path.resolve()), "audio": str(audio_path.resolve())},
            "keyframes": frames,
        })
    result = {
        "metadata": {
            "source_video": str(video.path.resolve()),
            "event_count": len(cards),
            "time_basis": "full_video_absolute_seconds",
            "method": "local_rule_draft_assets",
        },
        "events": cards,
    }
    (output_dir / "event_cards.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def build_unit_assets(
    candidate: CandidateRecord,
    units: list[dict[str, Any]],
    output_dir: Path,
    max_keyframes: int = 3,
) -> dict[str, Any]:
    """只为教学组织单元生成媒体资产；细粒度事件不单独切片。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found in PATH")
    video = candidate.videos.get("full")
    if not video or not video.path or not video.path.exists():
        raise FileNotFoundError("full teaching video was not found")

    output_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for unit in units:
        unit_id = str(unit["unit_id"])
        unit_dir = output_dir / unit_id
        frames_dir = unit_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        start, end = float(unit["start"]), float(unit["end"])
        duration = end - start
        video_path = unit_dir / "video.mp4"
        audio_path = unit_dir / "audio.wav"
        _run_media_command([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{start:.3f}", "-i", str(video.path), "-t", f"{duration:.3f}",
            "-c", "copy", "-movflags", "+faststart", str(video_path),
        ])
        _run_media_command([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{start:.3f}", "-i", str(video.path), "-t", f"{duration:.3f}",
            "-vn", "-ac", "1", "-ar", "16000", str(audio_path),
        ])
        timestamps = [start + duration * ratio for ratio in (0.1, 0.5, 0.9)][:max_keyframes]
        frames = []
        for frame_index, timestamp in enumerate(timestamps, start=1):
            frame_path = frames_dir / f"frame_{frame_index:02d}_{timestamp:.3f}.jpg"
            _run_media_command([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{timestamp:.3f}", "-i", str(video.path),
                "-frames:v", "1", "-vf", "format=yuvj420p", str(frame_path),
            ])
            frames.append({"timestamp": round(timestamp, 3), "path": str(frame_path.resolve())})
        cards.append({
            "unit_id": unit_id,
            "title": unit.get("title", ""),
            "start": start,
            "end": end,
            "duration": round(duration, 3),
            "event_ids": unit.get("event_ids", []),
            "assets": {
                "video": str(video_path.resolve()),
                "audio": str(audio_path.resolve()),
            },
            "keyframes": frames,
        })
    result = {
        "metadata": {
            "source_video": str(video.path.resolve()),
            "unit_count": len(cards),
            "time_basis": "full_video_absolute_seconds",
            "method": "teaching_unit_assets",
        },
        "units": cards,
    }
    (output_dir / "unit_cards.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def validate_event_assets(
    candidate: CandidateRecord,
    events_file: Path,
    cards_file: Path,
) -> dict[str, Any]:
    """验收正式事件和媒体资产，不重新调用模型。"""
    events_payload = json.loads(events_file.read_text(encoding="utf-8"))
    cards_payload = json.loads(cards_file.read_text(encoding="utf-8"))
    events = events_payload.get("events", [])
    cards = cards_payload.get("events", [])
    timeline = build_teaching_timeline(candidate)
    stage = timeline.get("stage", {})
    stage_start = float(stage.get("start", 0))
    stage_end = float(stage.get("end", 0))
    issues: list[str] = []
    warnings: list[str] = []
    gaps: list[dict[str, float]] = []
    previous_end = stage_start
    item_ids: list[int] = []

    for event in events:
        start, end = float(event["start"]), float(event["end"])
        if start < stage_start - 0.1 or end > stage_end + 0.1:
            issues.append(f"{event.get('event_id')}: outside teaching stage")
        if end <= start:
            issues.append(f"{event.get('event_id')}: non-positive duration")
        if start < previous_end - 0.1:
            issues.append(f"{event.get('event_id')}: overlaps previous event")
        if start > previous_end + 0.1:
            gaps.append({"start": round(previous_end, 3), "end": round(start, 3), "duration": round(start - previous_end, 3)})
        if float(event.get("duration", end - start)) > 120:
            warnings.append(f"{event.get('event_id')}: duration exceeds 120 seconds")
        item_ids.extend(int(item["index"]) for item in event.get("transcript_items", []))
        previous_end = max(previous_end, end)
    if previous_end < stage_end - 0.1:
        gaps.append({"start": round(previous_end, 3), "end": round(stage_end, 3), "duration": round(stage_end - previous_end, 3)})

    if len(events) != len(cards):
        issues.append(f"event/card count mismatch: {len(events)} vs {len(cards)}")
    if len(item_ids) != len(set(item_ids)):
        issues.append("transcript item is assigned to more than one event")
    expected_items = {int(item["index"]) for item in timeline.get("items", [])}
    missing_items = sorted(expected_items - set(item_ids))
    if missing_items:
        warnings.append(f"{len(missing_items)} transcript items are outside formal events")

    asset_checks = []
    for card in cards:
        assets = card.get("assets", {})
        video_ok = bool(assets.get("video") and Path(assets["video"]).exists())
        audio_ok = bool(assets.get("audio") and Path(assets["audio"]).exists())
        frames = card.get("keyframes", [])
        frame_count = sum(1 for frame in frames if frame.get("path") and Path(frame["path"]).exists())
        asset_checks.append({
            "event_id": card.get("event_id"),
            "video": video_ok,
            "audio": audio_ok,
            "frames": frame_count,
        })
        if not video_ok or not audio_ok or frame_count == 0:
            issues.append(f"{card.get('event_id')}: incomplete media assets")

    type_counts: dict[str, int] = {}
    for event in events:
        event_type = str(event.get("event_type", "unknown"))
        type_counts[event_type] = type_counts.get(event_type, 0) + 1
    return {
        "candidate_id": candidate.candidate_id,
        "status": "passed" if not issues else "failed",
        "event_count": len(events),
        "stage_range": {"start": stage_start, "end": stage_end},
        "type_counts": type_counts,
        "gaps": gaps,
        "asset_checks": asset_checks,
        "issues": issues,
        "warnings": warnings,
        "method": events_payload.get("metadata", {}).get("method"),
    }


def validate_unit_assets(
    candidate: CandidateRecord,
    events_file: Path,
    cards_file: Path,
) -> dict[str, Any]:
    """验收细粒度事件与教学组织单元媒体资产。"""
    events_payload = json.loads(events_file.read_text(encoding="utf-8"))
    cards_payload = json.loads(cards_file.read_text(encoding="utf-8"))
    events = events_payload.get("events", [])
    units = events_payload.get("teaching_units", [])
    cards = cards_payload.get("units", [])
    timeline = build_teaching_timeline(candidate)
    stage = timeline.get("stage", {})
    stage_start = float(stage.get("start", 0))
    stage_end = float(stage.get("end", 0))
    issues: list[str] = []
    warnings: list[str] = []
    previous_end = stage_start
    item_ids: list[int] = []
    for event in events:
        start, end = float(event["start"]), float(event["end"])
        if start < stage_start - 0.1 or end > stage_end + 0.1:
            issues.append(f"{event.get('event_id')}: outside teaching stage")
        if end <= start or start < previous_end - 0.1:
            issues.append(f"{event.get('event_id')}: invalid or overlapping boundary")
        previous_end = max(previous_end, end)
        item_ids.extend(int(item["index"]) for item in event.get("transcript_items", []))
    expected_items = {int(item["index"]) for item in timeline.get("items", [])}
    if set(item_ids) != expected_items:
        warnings.append("formal events do not cover every teaching transcript item exactly")

    event_ids = {str(event.get("event_id")) for event in events}
    unit_ids: set[str] = set()
    covered_events: set[str] = set()
    card_by_id = {str(card.get("unit_id")): card for card in cards}
    asset_checks = []
    for unit in units:
        unit_id = str(unit.get("unit_id"))
        unit_ids.add(unit_id)
        selected = {str(event_id) for event_id in unit.get("event_ids", [])}
        if not selected or not selected.issubset(event_ids):
            issues.append(f"{unit_id}: invalid event_ids")
        if covered_events.intersection(selected):
            issues.append(f"{unit_id}: event assigned to more than one unit")
        covered_events.update(selected)
        card = card_by_id.get(unit_id, {})
        assets = card.get("assets", {})
        video_ok = bool(assets.get("video") and Path(assets["video"]).exists())
        frame_count = sum(
            1 for frame in card.get("keyframes", [])
            if frame.get("path") and Path(frame["path"]).exists()
        )
        audio_ok = bool(assets.get("audio") and Path(assets["audio"]).exists())
        asset_checks.append({"unit_id": unit_id, "video": video_ok, "audio": audio_ok, "frames": frame_count})
        if not video_ok or not audio_ok or frame_count == 0:
            issues.append(f"{unit_id}: incomplete unit media assets")
    if covered_events != event_ids:
        issues.append("not every formal event is assigned to one teaching unit")
    if len(units) < 3 or len(units) > 12:
        warnings.append(f"teaching unit count is {len(units)}; review organizational granularity")
    return {
        "candidate_id": candidate.candidate_id,
        "status": "passed" if not issues else "failed",
        "event_count": len(events),
        "teaching_unit_count": len(units),
        "stage_range": {"start": stage_start, "end": stage_end},
        "asset_checks": asset_checks,
        "issues": issues,
        "warnings": warnings,
        "method": events_payload.get("metadata", {}).get("method"),
    }


def load_event_assets(candidate: CandidateRecord, cards_path: Path | None = None) -> list[EventAsset]:
    """加载已有事件资产；真实数据未明确前不自动猜测和重切视频。"""
    cards_path = cards_path or (candidate.root / "event_assets" / "event_cards.json")
    if not cards_path.exists():
        return []
    with cards_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload.get("events", payload) if isinstance(payload, dict) else payload
    assets: list[EventAsset] = []
    for row in rows or []:
        assets.append(
            EventAsset(
                event_id=str(row["event_id"]),
                event_type=str(row.get("event_type", "unknown")),
                start=float(row.get("start", 0)),
                end=float(row.get("end", 0)),
                title=str(row.get("title", "")),
                transcript=str(row.get("transcript", "")),
                video_path=Path(row["assets"]["video"]) if row.get("assets", {}).get("video") else None,
                audio_path=Path(row["assets"]["audio"]) if row.get("assets", {}).get("audio") else None,
                frame_paths=[Path(frame["path"]) for frame in row.get("keyframes", []) if frame.get("path")],
                metadata=row,
            )
        )
    return assets


def build_facts(
    candidate: CandidateRecord,
    processed_dir: Path,
    *,
    include_psych_audio: bool = False,
) -> dict[str, Any]:
    """把预处理事实收拢成一个可读的 facts.json。

    这里故意不生成 Agent 证据，也不判断评分条目是否达成；只保存后续 Agent
    需要的时间线、事件、媒体路径、客观测量和质量状态。
    """
    timeline = build_teaching_timeline(candidate)
    work_dir = processed_dir / "_work"
    draft_file = work_dir / "teaching_events_draft.json"
    formal_file = work_dir / "teaching_events.json"
    cards_file = processed_dir / "unit_assets" / "unit_cards.json"
    quality_file = processed_dir / "event_quality_report.json"

    draft = json.loads(draft_file.read_text(encoding="utf-8")) if draft_file.exists() else {"events": []}
    formal = json.loads(formal_file.read_text(encoding="utf-8")) if formal_file.exists() else None
    cards = json.loads(cards_file.read_text(encoding="utf-8")) if cards_file.exists() else {"events": []}
    quality = json.loads(quality_file.read_text(encoding="utf-8")) if quality_file.exists() else None

    formal_events = formal.get("events", []) if isinstance(formal, dict) else []
    source_events = formal_events or draft.get("events", [])
    event_items = [_compact_event(row, processed_dir.parent) for row in source_events]
    formal_units = formal.get("teaching_units", []) if isinstance(formal, dict) else []
    measurements = build_audio_measurements(timeline, source_events, formal_units)
    if include_psych_audio:
        psych_summary, _psych_report = build_psych_audio_measurements(
            candidate, processed_dir / "psych_quality_report.json"
        )
        measurements["audio"] = {
            "status": "waveform_derived" if psych_summary.get("audio_available") else "unavailable",
            "scope": "whole_interview_and_stage_level",
            "psych_quality": psych_summary,
        }
        measurements["psychological_assistive"] = psych_summary
    else:
        measurements["audio"] = {
            "status": "not_requested",
            "scope": "whole_interview_and_stage_level",
            "reason": "波形音频指标通过 python -m preprocessing.commands audio 单独生成。",
        }
        measurements["psychological_assistive"] = {
            "available": False,
            "status": "not_requested",
            "source": "psych_quality_eval",
            "final_score_hidden": True,
        }
    card_units = cards.get("units", []) if isinstance(cards, dict) else []
    units_by_id = {str(row.get("unit_id")): row for row in card_units}
    unit_items = []
    for unit in formal_units:
        row = dict(unit)
        asset_row = units_by_id.get(str(unit.get("unit_id")), {})
        assets = asset_row.get("assets", {})
        row["assets"] = {
            "video": _relative_to_output(assets.get("video"), processed_dir.parent),
            "audio": _relative_to_output(assets.get("audio"), processed_dir.parent),
            "frames": [
                {
                    "timestamp": frame.get("timestamp"),
                    "path": _relative_to_output(frame.get("path"), processed_dir.parent),
                }
                for frame in asset_row.get("keyframes", [])
            ],
        }
        unit_items.append(row)

    status = "formal" if formal_events and formal_units else "draft"
    stage = timeline.get("stage", {})
    stage_facts = _build_stage_facts(candidate)
    return {
        "question": question_fields(candidate.metadata.get("question")),
        "candidate": {
            "candidate_id": candidate.candidate_id,
            "question": candidate.exam_question,
            "reference_scores": {
                "dimensions": candidate.reference_scores.dimensions,
                "total": candidate.reference_scores.total,
            },
            "lesson_plan_available": bool(candidate.lesson_plan),
        },
        "lesson_plan": build_lesson_plan_facts(candidate),
        "teaching_stage": {
            "stage_id": stage.get("stage_id"),
            "start": stage.get("start"),
            "end": stage.get("end"),
            "duration": round(float(stage["end"]) - float(stage["start"]), 3)
            if stage.get("start") is not None and stage.get("end") is not None else None,
        },
        "stages": stage_facts,
        "transcript": {
            "time_basis": "full_video_absolute_seconds",
            "items": build_interview_transcript(candidate, stage_facts),
        },
        "events": {
            "status": status,
            "metadata": deepcopy(formal.get("metadata", {})) if isinstance(formal, dict) else {},
            "items": event_items,
        },
        "teaching_units": {
            "status": status,
            "items": unit_items,
        },
        "measurements": measurements,
        "quality": quality,
        "metadata": {
            "fact_layer_only": True,
            "agent_evidence_not_generated": True,
        },
    }


def build_lesson_plan_facts(candidate: CandidateRecord) -> dict[str, Any]:
    """整理 Agent6 使用的原始教案、OCR文本和页级结构。"""

    lesson_root = candidate.root / "lesson_plan"
    handwriting_path = lesson_root / "handwriting.json"
    raw = {}
    if handwriting_path.exists():
        try:
            raw = json.loads(handwriting_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}

    pages: list[dict[str, Any]] = []
    cleaned_lines: list[str] = []
    for page in raw.get("pages", []) if isinstance(raw, dict) else []:
        result = page.get("result", {}) if isinstance(page, dict) else {}
        lines = [str(line).strip() for line in result.get("lines", []) if str(line).strip()]
        cleaned = [
            line for line in lines
            if not re.search(r"等第|主考官|考试日期|考试时间|考官签字", line)
        ]
        cleaned_lines.extend(cleaned)
        pages.append({
            "page": page.get("page"),
            "image": str(candidate.root / page.get("image")) if page.get("image") else None,
            "empty": result.get("empty"),
            "ocr_text": "\n".join(lines),
            "cleaned_text": "\n".join(cleaned),
            "sections": result.get("sections", {}),
            "sections_canonical": result.get("sections_canonical", {}),
            "uncertain": result.get("uncertain", []),
            "confidence": result.get("confidence"),
        })

    page_files = sorted(lesson_root.glob("source_p*"))
    original_files = [str(path) for path in page_files]
    pdf_path = candidate.root / f"{candidate.candidate_id.split('_')[0]}.pdf"
    if pdf_path.exists():
        original_files.insert(0, str(pdf_path))
    raw_text = "\n".join(
        page.get("ocr_text", "") for page in pages if page.get("ocr_text")
    )
    return {
        "available": bool(raw_text or original_files),
        "ocr_source": str(handwriting_path) if handwriting_path.exists() else None,
        "raw_ocr_text": raw_text,
        "cleaned_text": "\n".join(cleaned_lines),
        "original_files": original_files,
        "pages": pages,
        "cleaning_notes": [
            "已移除考官等第、主考官和考试日期等非教学设计内容。",
            "OCR不确定内容保留在uncertain字段，不根据上下文擅自补写。",
        ],
    }


def _build_stage_facts(candidate: CandidateRecord) -> dict[str, Any]:
    """保存三个面试阶段的边界和媒体路径，不复制阶段转写文本。"""

    aliases = {
        "structured_qa": "structured_qa",
        "part1_structured_qa": "structured_qa",
        "teaching": "teaching",
        "teaching_demo": "teaching",
        "part2_teaching_demo": "teaching",
        "defense": "defense",
        "defense_qa": "defense",
        "part3_defense_qa": "defense",
    }
    rows: dict[str, Any] = {}
    for item in candidate.metadata.get("media", {}).get("stages", []):
        if not isinstance(item, dict):
            continue
        raw_stage_name = str(item.get("stage_name", item.get("stage_id", "")))
        stage_name = aliases.get(raw_stage_name, raw_stage_name)
        video = item.get("video", {})
        transcript = item.get("transcript", {})
        try:
            start = float(video["start_sec_in_full"])
            end = float(video["end_sec_in_full"])
        except (KeyError, TypeError, ValueError):
            continue
        video_path = candidate.root / str(video.get("path", "")) if video.get("path") else None
        transcript_path = (
            candidate.root / str(transcript.get("path", ""))
            if transcript.get("path")
            else None
        )
        rows[stage_name] = {
            "start": start,
            "end": end,
            "duration": round(end - start, 3),
            "video": str(video_path) if video_path else None,
            "transcript": str(transcript_path) if transcript_path else None,
        }
    full_video = candidate.videos.get("full")
    return {
        "time_basis": "full_video_absolute_seconds",
        "items": rows,
        "full_video": str(full_video.path) if full_video and full_video.path else None,
    }


def build_audio_measurements(
    timeline: dict[str, Any], events: list[dict[str, Any]], units: list[dict[str, Any]]
) -> dict[str, Any]:
    """根据带时间戳转写计算可审计的言语/教学客观指标。

    这里不调用模型，也不把音频发送出去。当前样本只有句级时间戳，因此先计算
    字符速率、填充词、句间停顿和提问后等待；真正的音高、响度等波形指标后续可在
    同一字段下补充，不改变 Agent 输入契约。
    """
    items = timeline.get("items", [])
    if not items:
        return {"status": "missing_transcript", "speech": {}, "teaching": {}}
    items = sorted(items, key=lambda row: float(row.get("start", 0)))
    start = float(items[0]["start"])
    end = float(items[-1]["end"])
    duration = max(0.0, end - start)
    voiced_duration = sum(
        max(0.0, float(row["end"]) - float(row["start"])) for row in items
    )
    text = "".join(str(row.get("text", "")) for row in items)
    fillers = ("嗯", "啊", "呃", "哦", "唉", "这个", "那个", "就是说")
    filler_counts = {word: text.count(word) for word in fillers if text.count(word)}
    filler_total = sum(filler_counts.values())
    gaps = []
    for left, right in zip(items, items[1:]):
        gap = max(0.0, float(right["start"]) - float(left["end"]))
        if gap >= 0.5:
            gaps.append({
                "after_index": left.get("index"),
                "start": round(float(left["end"]), 3),
                "end": round(float(right["start"]), 3),
                "duration": round(gap, 3),
            })
    questions = []
    for index, row in enumerate(items):
        if "？" not in str(row.get("text", "")) and "?" not in str(row.get("text", "")):
            continue
        wait = 0.0
        if index + 1 < len(items):
            wait = max(0.0, float(items[index + 1]["start"]) - float(row["end"]))
        questions.append({
            "item_index": row.get("index"),
            "at": float(row["end"]),
            "wait": round(wait, 3),
            "text": str(row.get("text", ""))[:80],
        })
    event_by_id = {str(event.get("event_id")): event for event in events}
    unit_measurements = []
    for unit in units:
        unit_events = [
            event_by_id[str(event_id)]
            for event_id in unit.get("event_ids", [])
            if str(event_id) in event_by_id
        ]
        unit_item_ids = {
            int(item.get("index"))
            for event in unit_events
            for item in event.get("transcript_items", [])
            if item.get("index") is not None
        }
        unit_items = [item for item in items if int(item.get("index")) in unit_item_ids]
        unit_text = "".join(str(item.get("text", "")) for item in unit_items)
        unit_start = float(unit.get("start", 0))
        unit_end = float(unit.get("end", 0))
        unit_duration = max(0.0, unit_end - unit_start)
        unit_gaps = [gap for gap in gaps if gap["start"] >= unit_start and gap["end"] <= unit_end]
        unit_questions = [question for question in questions if unit_start <= question["at"] <= unit_end]
        unit_filler_count = sum(unit_text.count(word) for word in fillers)
        unit_measurements.append({
            "unit_id": unit.get("unit_id"),
            "duration": round(unit_duration, 3),
            "character_count": len(unit_text),
            "characters_per_minute": round(len(unit_text) / unit_duration * 60, 1)
            if unit_duration else 0.0,
            "filler_count": unit_filler_count,
            "filler_per_minute": round(unit_filler_count / unit_duration * 60, 2)
            if unit_duration else 0.0,
            "pause_count_ge_0_5s": len(unit_gaps),
            "max_pause": round(max((gap["duration"] for gap in unit_gaps), default=0.0), 3),
            "question_count": len(unit_questions),
            "question_waits": [question["wait"] for question in unit_questions],
        })
    return {
        "status": "timestamp_derived",
        "speech": {
            "rate_basis": "transcript_characters_over_voiced_timestamp_duration",
            "duration": round(duration, 3),
            "voiced_duration": round(voiced_duration, 3),
            "character_count": len(text),
            "characters_per_minute": round(len(text) / voiced_duration * 60, 1)
            if voiced_duration else 0.0,
            "filler_count": filler_total,
            "filler_per_minute": round(filler_total / duration * 60, 2) if duration else 0.0,
            "filler_counts": filler_counts,
            "pause_count_ge_0_5s": len(gaps),
            "max_pause": round(max((row["duration"] for row in gaps), default=0.0), 3),
            "pauses": gaps,
            "questions": questions,
            "waveform_features": "pending",
        },
        "teaching": {
            "unit_measurements": unit_measurements,
            "question_count": len(questions),
            "question_wait_ge_3s": sum(1 for row in questions if row["wait"] >= 3.0),
            "question_wait_lt_1s": sum(1 for row in questions if row["wait"] < 1.0),
        },
    }


def _compact_event(row: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """只保留事件事实；事件文本通过 transcript_item_indices 关联。"""
    item_rows = row.get("transcript_items", [])
    item_indices = []
    for item in item_rows:
        if isinstance(item, dict) and item.get("index") is not None:
            item_indices.append(int(item["index"]))
        elif isinstance(item, int):
            item_indices.append(item)

    assets = dict(row.get("assets", {}))
    compact = {
        "event_id": row.get("event_id"),
        "unit_id": row.get("unit_id"),
        "type": row.get("event_type", row.get("type", "unknown")),
        "title": row.get("title", ""),
        "start": row.get("start"),
        "end": row.get("end"),
        "duration": row.get("duration"),
        "transcript_item_indices": item_indices,
        "phases": deepcopy(row.get("phases", [])),
        "scope": row.get("scope", "unclear"),
        "notes": row.get("notes", ""),
        "annotations": deepcopy(row.get("annotations", [])),
    }
    if assets:
        compact["assets"] = {
            "video": _relative_to_output(assets.get("video"), output_dir),
            "audio": _relative_to_output(assets.get("audio"), output_dir),
            "frames": [
                {
                    "timestamp": frame.get("timestamp"),
                    "path": _relative_to_output(frame.get("path"), output_dir),
                }
                for frame in row.get("keyframes", [])
            ],
        }
    return compact


def _relative_to_output(value: Any, output_dir: Path) -> str | None:
    """将事件资产绝对路径压缩为相对 outputs/<candidate> 的路径。"""
    if not value:
        return None
    path = Path(str(value))
    try:
        return str(path.resolve().relative_to(output_dir.resolve()))
    except ValueError:
        return str(value)


def build_evidence(candidate: CandidateRecord, assets: list[EventAsset]) -> dict[str, EvidencePackage]:
    """从同一事件底座生成四类 Agent 证据包。"""
    common = [
        {
            "event_id": event.event_id,
            "event_type": event.event_type,
            "start": event.start,
            "end": event.end,
            "duration": max(0.0, event.end - event.start),
            "title": event.title,
            "transcript": event.transcript,
            "video": str(event.video_path) if event.video_path else None,
            "audio": str(event.audio_path) if event.audio_path else None,
            "frames": [str(p) for p in event.frame_paths],
        }
        for event in assets
    ]
    appearance_types = {"opening", "lecture_explanation", "question_interaction", "board_writing", "summary_closure"}
    evaluation_types = {"question_interaction", "feedback_response", "summary_closure", "activity_instruction"}

    def package(agent: str, selected: set[str]) -> EvidencePackage:
        rows = [row for row in common if row["event_type"] in selected]
        return EvidencePackage(agent=agent, candidate_id=candidate.candidate_id, events=rows)

    return {
        "appearance": package("appearance", appearance_types),
        "verbal": EvidencePackage("verbal", candidate.candidate_id, events=common),
        "teaching_implementation": EvidencePackage(
            "teaching_implementation", candidate.candidate_id, events=common,
            timeline_transcript=common,
        ),
        "teaching_evaluation": EvidencePackage(
            "teaching_evaluation", candidate.candidate_id,
            events=[row for row in common if row["event_type"] in evaluation_types],
            timeline_transcript=common,
        ),
    }


def build_stage_only_evidence(candidate: CandidateRecord) -> dict[str, EvidencePackage]:
    """在教学事件尚未生成时，输出明确标注为 stage-only 的临时证据包。"""
    timeline = build_teaching_timeline(candidate)
    row = {
        "event_id": "stage_02_teaching_demo",
        "event_type": "teaching_demo_stage",
        "start": timeline.get("stage", {}).get("start"),
        "end": timeline.get("stage", {}).get("end"),
        "transcript_items": timeline.get("items", []),
        "video": str(candidate.root / "media" / "part2_teaching_demo.mp4"),
        "stage_only": True,
    }
    warning = "仅完成试讲阶段截取，尚未完成教学事件切分；不可作为最终 Agent7/8 输入。"
    return {
        name: EvidencePackage(
            agent=name,
            candidate_id=candidate.candidate_id,
            events=[row],
            timeline_transcript=timeline.get("items", []),
            warnings=[warning],
        )
        for name in ("appearance", "verbal", "teaching_implementation", "teaching_evaluation")
    }
