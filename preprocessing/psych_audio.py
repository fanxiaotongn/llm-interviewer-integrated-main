"""把心理素质实验中的音频分析接入统一 facts 层。

本模块只负责适配和压缩结果：完整审计报告单独保存，facts 只保留阶段级
客观指标和给 Agent2 使用的方向性辅助信号，不保存本地心理素质最终分数。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from workflow.state import CandidateRecord


STAGE_ALIASES = {
    "structured_qa": "structured_qa",
    "part1_structured_qa": "structured_qa",
    "structured": "structured_qa",
    "teaching": "teaching",
    "teaching_demo": "teaching",
    "part2_teaching_demo": "teaching",
    "defense": "defense",
    "defense_qa": "defense",
    "part3_defense_qa": "defense",
}


def _load_timestamped_transcript(candidate: CandidateRecord) -> list[dict[str, Any]]:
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
        if end <= start:
            continue
        rows.append(
            {
                "index": index,
                "start": start,
                "end": end,
                "text": str(row.get("text", "")),
                "speaker": str(row.get("speaker", "")),
                "role": row.get("role"),
            }
        )
    return rows


def _stage_boundaries(candidate: CandidateRecord) -> dict[str, Any]:
    result: dict[str, Any] = {}
    manifest_stages = candidate.metadata.get("media", {}).get("stages", [])
    for row in manifest_stages:
        video = row.get("video", {}) if isinstance(row, dict) else {}
        name = str(row.get("stage_name", row.get("stage_id", "")))
        stage = STAGE_ALIASES.get(name)
        if not stage:
            continue
        try:
            start = float(video["start_sec_in_full"])
            end = float(video["end_sec_in_full"])
        except (KeyError, TypeError, ValueError):
            continue
        result[stage] = {"start": start, "end": end}

    if len(result) < 3:
        path = candidate.root / "others" / "segments.json"
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            for row in value.get("segments", []) if isinstance(value, dict) else []:
                name = str(row.get("name", ""))
                stage = STAGE_ALIASES.get(name)
                if not stage:
                    continue
                try:
                    result[stage] = {"start": float(row["start"]), "end": float(row["end"])}
                except (KeyError, TypeError, ValueError):
                    continue
    if result:
        result["excluded_after"] = max(row["end"] for row in result.values())
    return result


def _full_media_path(candidate: CandidateRecord) -> Path | None:
    full = candidate.videos.get("full")
    if full and full.path and full.path.exists():
        return full.path
    path = candidate.root / "media" / f"{candidate.candidate_id.split('_')[0]}.mp4"
    return path if path.exists() else None


def _compact_result(result: dict[str, Any], report_path: Path) -> dict[str, Any]:
    assistive = result.get("llm_assistive_evidence", {})
    for_model = assistive.get("for_model", {}) if isinstance(assistive, dict) else {}
    input_meta = result.get("input", {}).get("audio_meta", {})
    indicators = []
    for item in result.get("indicators", []):
        if not isinstance(item, dict):
            continue
        indicators.append(
            {
                "key": item.get("key"),
                "name": item.get("name"),
                "value": item.get("value"),
                "available": item.get("available", False),
                "use_policy": item.get("use_policy"),
            }
        )
    return {
        "available": bool(result.get("available")),
        "audio_available": bool(input_meta.get("used")),
        "source": "psych_quality_eval",
        "scope": "whole_interview_and_stage_level",
        "indicators": indicators,
        "stage_plain_summary": for_model.get("stage_plain_summary", {}),
        "directional_signals": for_model.get("overall_plain_language_summary", []),
        "element_impact_summary": for_model.get("element_impact_summary", {}),
        "use_policy": for_model.get("signal_policy", {}),
        "limitations": result.get("limitations", []),
        "warnings": result.get("warnings", []),
        "reason": input_meta.get("error") if not input_meta.get("used") else None,
        "audit_report": str(report_path),
        "final_score_hidden": True,
    }


def build_psych_audio_measurements(
    candidate: CandidateRecord, report_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """运行一次本地心理素质音频分析并返回 facts 摘要和完整报告。"""

    media_path = _full_media_path(candidate)
    transcript = _load_timestamped_transcript(candidate)
    boundaries = _stage_boundaries(candidate)
    if not media_path or not transcript or len(boundaries) < 4:
        reason = "缺少完整面试视频、带时间戳转写或三阶段边界"
        return (
            {
                "available": False,
                "source": "psych_quality_eval",
                "scope": "whole_interview_and_stage_level",
                "reason": reason,
                "final_score_hidden": True,
            },
            {"available": False, "reason": reason},
        )

    try:
        from preprocessing.psych_quality_metrics import Segment, evaluate_loaded_segments

        segments = [
            Segment(
                start=row["start"],
                end=row["end"],
                text=row["text"],
                speaker=row.get("speaker"),
                role=row.get("role") if row.get("role") in {"candidate", "interviewer"} else None,
            )
            for row in transcript
        ]
        # Windows 沙箱中的系统 TEMP 目录可能不可写；将实验脚本的临时 WAV
        # 定向到当前考生的 processed 目录，避免依赖系统临时目录权限。
        temp_root = report_path.parent / "_work" / "psych_audio_tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        previous_tempdir = tempfile.tempdir
        tempfile.tempdir = str(temp_root)
        try:
            result = evaluate_loaded_segments(segments, boundaries, media_path)
        finally:
            tempfile.tempdir = previous_tempdir
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return _compact_result(result, report_path), result
    except Exception as error:
        return (
            {
                "available": False,
                "source": "psych_quality_eval",
                "scope": "whole_interview_and_stage_level",
                "reason": str(error),
                "final_score_hidden": True,
            },
            {"available": False, "reason": str(error)},
        )
