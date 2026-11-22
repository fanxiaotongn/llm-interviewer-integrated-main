#!/usr/bin/env python3
"""Explainable scoring for teacher-interview professional identity, psychology,
and thinking quality.

The script intentionally separates objective preprocessing from semantic scoring:

1. Parse timestamped ASR JSON.
2. Detect structured Q&A, teaching demonstration, defense, and post-interview
   examiner discussion.
3. Calculate auxiliary text/audio features locally.
4. Ask a DeepSeek-compatible chat model to extract evidence.
5. Ask the model to score each assessment element with evidence.
6. Calculate the dimension score locally from the element scores and weights.

Example:

    python -m scoring.teacher_interview_experiment \
      --transcript transcript.json \
      --audio interview.mp3 \
      --output report.json

The script asks the configured language model to read the speaker-labelled
transcript JSON and identify candidate/interviewer utterances segment by
segment. Speaker IDs are used only as supporting evidence, so transcripts that
incorrectly place both roles under one speaker ID can still be classified from
the utterance content and interview flow.

Dependencies:
    pip install requests
Audio/video feature extraction:
    ffmpeg must be available on PATH, or install imageio-ffmpeg in the
    Python environment used to run this script.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import audioop

from config.rubrics.loader import load_dimension_scoring, load_text_calibration

try:
    import requests
except ImportError:  # pragma: no cover - explained by the CLI error
    requests = None

try:
    from preprocessing import psych_quality_metrics as psych_quality_eval
except Exception as error:  # pragma: no cover - optional local helper
    psych_quality_eval = None
    PSYCH_QUALITY_IMPORT_ERROR = str(error)
else:
    PSYCH_QUALITY_IMPORT_ERROR = None


FILLERS = (
    "嗯",
    "呃",
    "啊",
    "这个",
    "那个",
    "就是",
    "然后",
    "怎么说",
    "就是说",
)

STAGE_ORDER = ("structured_qa", "teaching", "defense")
STAGE_LABELS = {
    "structured_qa": "结构化问答",
    "teaching": "试讲",
    "defense": "答辩",
}


SCORING_FRAMEWORK: dict[str, Any] = {
    dimension: load_dimension_scoring(dimension)
    for dimension in ("professional_identity", "psychological_quality", "thinking_quality")
}
_text_calibration = load_text_calibration()
MID_BAND_CALIBRATION_GUIDE: dict[str, Any] = _text_calibration["mid_band_guide"]
DIMENSION_SCORING_CALIBRATION: dict[str, list[str]] = _text_calibration["dimensions"]

@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    role: str | None = None
    stage: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", "", text).strip()


def chinese_char_count(text: str) -> int:
    return len(re.findall(r"[\u3400-\u9fff]", text or ""))


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_segments(path: Path) -> list[Segment]:
    raw = load_json(path)
    if isinstance(raw, dict):
        raw = raw.get("segments") or raw.get("data") or raw.get("result")
    if not isinstance(raw, list):
        raise ValueError("转写 JSON 必须是数组，或包含 segments/data/result 数组。")

    segments: list[Segment] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        try:
            start = float(item.get("start", item.get("start_time")))
            end = float(item.get("end", item.get("end_time")))
        except (TypeError, ValueError):
            continue
        text = str(item.get("text", item.get("content", ""))).strip()
        if not text or end < start:
            continue
        speaker = item.get("speaker")
        segments.append(
            Segment(
                start=start,
                end=end,
                text=text,
                speaker=None if speaker is None else str(speaker),
            )
        )
    if not segments:
        raise ValueError("转写 JSON 中没有可用的 start/end/text 片段。")
    return sorted(segments, key=lambda segment: (segment.start, segment.end))


def assign_inferred_roles(
    segments: list[Segment], candidate_segment_indexes: set[int]
) -> None:
    """Assign model-inferred roles at segment level."""
    for index, segment in enumerate(segments):
        segment.role = "candidate" if index in candidate_segment_indexes else "interviewer"


def find_time(segments: Iterable[Segment], patterns: Iterable[str]) -> float | None:
    compiled = [re.compile(pattern) for pattern in patterns]
    for segment in segments:
        if any(pattern.search(segment.text) for pattern in compiled):
            return segment.start
    return None


def find_last_time(segments: Iterable[Segment], patterns: Iterable[str]) -> float | None:
    compiled = [re.compile(pattern) for pattern in patterns]
    found = [
        segment.start
        for segment in segments
        if any(pattern.search(segment.text) for pattern in compiled)
    ]
    return max(found) if found else None


def detect_boundaries(segments: list[Segment]) -> dict[str, Any]:
    """Find coarse stage intervals; manual boundaries can override these."""
    first_question = find_time(segments, (r"第一题", r"请听题"))
    structured_start = first_question if first_question is not None else segments[0].start

    teaching_marker = find_time(
        segments,
        (r"请进行试讲", r"开始试讲", r"现在开始"),
    )
    teaching_start = teaching_marker if teaching_marker is not None else None

    defense_marker = find_time(
        segments,
        (r"请回答问题", r"回答两个问题", r"回答问题"),
    )
    defense_start = defense_marker if defense_marker is not None else None

    closing_marker = find_last_time(
        segments,
        (r"谢谢老师", r"谢谢考官", r"面试结束"),
    )
    transcript_end = max(segment.end for segment in segments)

    # The official interview ends at the last closing courtesy. Text after it
    # is commonly examiner discussion and must never enter the candidate score.
    scored_end = closing_marker if closing_marker is not None else transcript_end
    if closing_marker is not None:
        closing_segments = [
            segment
            for segment in segments
            if segment.start >= closing_marker and segment.start <= closing_marker + 8
        ]
        if closing_segments:
            # Keep only the segment containing the closing courtesy. Later
            # segments may be examiner discussion accidentally captured by ASR.
            scored_end = next(
                (
                    segment.end
                    for segment in closing_segments
                    if re.search(r"谢谢老师|谢谢考官", segment.text)
                ),
                closing_segments[0].end,
            )

    if teaching_start is None:
        teaching_start = structured_start
    if defense_start is None:
        defense_start = scored_end

    teaching_start = max(teaching_start, structured_start)
    defense_start = max(defense_start, teaching_start)
    scored_end = max(scored_end, defense_start)

    return {
        "structured_qa": {"start": structured_start, "end": teaching_start},
        "teaching": {"start": teaching_start, "end": defense_start},
        "defense": {"start": defense_start, "end": scored_end},
        "excluded_after": scored_end,
        "detection_notes": [
            "阶段边界由转写中的流程标记自动估计；建议正式使用时人工复核。",
            "面试结束后的语音被排除，避免考官复盘污染评分。",
        ],
    }


def apply_segments_file(
    detected: dict[str, Any], path: Path | None
) -> dict[str, Any]:
    """Override automatically detected stages from the pipeline segments.json."""
    if path is None:
        return detected
    raw = load_json(path)
    rows = raw.get("segments") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        raise ValueError("segments JSON 必须包含顶层 segments 数组。")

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
    mapped: dict[str, dict[str, float]] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        raw_name = str(item.get("name") or item.get("stage_name") or "").strip()
        stage = aliases.get(raw_name)
        if stage is None:
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"segments JSON 中 {raw_name} 的 start/end 无效。") from error
        if end <= start:
            raise ValueError(f"segments JSON 中 {raw_name} 的 end 必须大于 start。")
        mapped[stage] = {"start": start, "end": end}
        metadata[stage] = {
            key: item.get(key)
            for key in ("name", "label", "confidence", "boundary_text")
            if item.get(key) is not None
        }

    missing = [stage for stage in STAGE_ORDER if stage not in mapped]
    if missing:
        raise ValueError(
            "segments JSON 缺少必要阶段：" + ", ".join(missing)
        )
    if mapped["structured_qa"]["end"] > mapped["teaching"]["start"]:
        raise ValueError("segments JSON 中结构化问答与试讲时间重叠。")
    if mapped["teaching"]["end"] > mapped["defense"]["start"]:
        raise ValueError("segments JSON 中试讲与答辩时间重叠。")

    for stage in STAGE_ORDER:
        detected[stage] = mapped[stage]
    detected["excluded_after"] = mapped["defense"]["end"]
    detected["segments_source"] = str(path)
    detected["segments_metadata"] = metadata
    detected.setdefault("detection_notes", []).append(
        "阶段边界直接使用 pipeline segments.json，跳过自动边界结果。"
    )
    return detected


def assign_stages(segments: list[Segment], boundaries: dict[str, Any]) -> None:
    for segment in segments:
        if segment.start >= boundaries["excluded_after"]:
            segment.stage = "excluded"
            continue
        for stage in STAGE_ORDER:
            interval = boundaries[stage]
            if segment.end >= interval["start"] and segment.start < interval["end"]:
                segment.stage = stage
                break
        if segment.stage is None:
            segment.stage = "preamble"


def stage_segments(
    segments: list[Segment], stage: str, role: str | None = None
) -> list[Segment]:
    return [
        segment
        for segment in segments
        if segment.stage == stage and (role is None or segment.role == role)
    ]


def format_segments(segments: list[Segment], max_chars: int = 12000) -> str:
    lines: list[str] = []
    used = 0
    for segment in segments:
        role = segment.role or f"说话人{segment.speaker or '?'}"
        line = f"[{segment.start:.2f}-{segment.end:.2f}] {role}: {segment.text}"
        if used + len(line) > max_chars:
            lines.append("[后续文本因长度限制省略]")
            break
        lines.append(line)
        used += len(line)
    return "\n".join(lines)


def segment_text(segments: list[Segment]) -> str:
    return "".join(segment.text for segment in segments)


def compact_segment_span(segments: list[Segment]) -> dict[str, Any]:
    if not segments:
        return {"start": None, "end": None, "text": ""}
    return {
        "start": round(segments[0].start, 3),
        "end": round(segments[-1].end, 3),
        "text": segment_text(segments),
    }


def is_procedural_closing(text: str) -> bool:
    return bool(
        re.search(r"面试结束|离场|黑板擦|擦去|试讲稿|教学设计留下", text or "")
    )


def build_defense_qa_pairs(segments: list[Segment]) -> list[dict[str, Any]]:
    """Pair interviewer defense prompts with the candidate answer that follows.

    Defense is evaluated as a post-teaching exchange: examiner questions usually
    target the just-finished teaching demonstration, so the model needs the
    question and answer together rather than candidate text alone.
    """
    ordered = sorted(
        [segment for segment in segments if segment.stage == "defense"],
        key=lambda segment: (segment.start, segment.end),
    )
    pairs: list[dict[str, Any]] = []
    current_question: list[Segment] = []
    current_answer: list[Segment] = []

    def flush() -> None:
        nonlocal current_question, current_answer
        if not current_question and not current_answer:
            return
        question_text = segment_text(current_question)
        answer_text = segment_text(current_answer)
        if is_procedural_closing(question_text) or not answer_text.strip():
            current_question = []
            current_answer = []
            return
        pairs.append(
            {
                "question": compact_segment_span(current_question),
                "answer": compact_segment_span(current_answer),
                "question_transcript": format_segments(current_question, max_chars=2000),
                "answer_transcript": format_segments(current_answer, max_chars=4000),
            }
        )
        current_question = []
        current_answer = []

    for segment in ordered:
        if segment.role == "interviewer":
            if current_answer:
                flush()
            current_question.append(segment)
        elif segment.role == "candidate":
            current_answer.append(segment)
        else:
            if current_answer:
                current_answer.append(segment)
            else:
                current_question.append(segment)
    flush()
    return pairs


def build_post_teaching_defense_context(segments: list[Segment]) -> dict[str, Any]:
    teaching_candidate = stage_segments(segments, "teaching", "candidate")
    teaching_all = stage_segments(segments, "teaching")
    defense_all = stage_segments(segments, "defense")
    defense_candidate = stage_segments(segments, "defense", "candidate")
    return {
        "purpose": (
            "用于评价试讲后答辩的闭合度：考官提问通常基于考生试讲，"
            "考生回答既要回应考官问题，也要能回扣或修正自己的试讲内容。"
        ),
        "teaching_context": {
            "candidate_transcript": format_segments(teaching_candidate or teaching_all, max_chars=10000),
            "all_speakers_transcript": format_segments(teaching_all, max_chars=10000),
            "text_features": transcript_features(teaching_candidate or teaching_all),
        },
        "defense_context": {
            "candidate_transcript": format_segments(defense_candidate or defense_all, max_chars=8000),
            "all_speakers_transcript": format_segments(defense_all, max_chars=10000),
            "qa_pairs": build_defense_qa_pairs(segments),
            "candidate_text_features": transcript_features(defense_candidate or defense_all),
            "all_speakers_text_features": transcript_features(defense_all),
        },
        "model_use_policy": (
            "先理解试讲中考生讲了什么，再看考官问了什么，最后判断考生回答是否同时贴合问题和试讲；"
            "若回答只泛泛作答、答非所问、不能解释或修正试讲内容，应作为思维品质和答辩有效性的限制性证据。"
        ),
    }


def filler_counts(text: str) -> dict[str, int]:
    return {filler: len(re.findall(re.escape(filler), text)) for filler in FILLERS}


def transcript_features(segments: list[Segment]) -> dict[str, Any]:
    if not segments:
        return {"segment_count": 0, "text_chars": 0}
    text = "".join(segment.text for segment in segments)
    duration = max(0.01, segments[-1].end - segments[0].start)
    gaps = [
        max(0.0, current.start - previous.end)
        for previous, current in zip(segments, segments[1:])
    ]
    long_gaps = [gap for gap in gaps if gap >= 1.5]
    chars = chinese_char_count(text)
    fillers = filler_counts(text)
    return {
        "segment_count": len(segments),
        "start": round(segments[0].start, 3),
        "end": round(segments[-1].end, 3),
        "duration_seconds": round(duration, 3),
        "text_chars": chars,
        "chars_per_second": round(chars / duration, 3),
        "gap_count": len(gaps),
        "long_gap_count_ge_1_5s": len(long_gaps),
        "long_gap_seconds_total": round(sum(long_gaps), 3),
        "max_gap_seconds": round(max(gaps, default=0.0), 3),
        "filler_counts_auxiliary": fillers,
        "filler_count_total_auxiliary": sum(fillers.values()),
    }


def answer_latency_features(
    segments: list[Segment], candidate_only: bool = True
) -> dict[str, Any]:
    """Compute response-start latency when role labels are available.

    If roles are unavailable, return a transparent null rather than inventing
    examiner/candidate boundaries.
    """
    if candidate_only and not any(segment.role == "candidate" for segment in segments):
        return {"available": False, "reason": "没有候选人说话人标记"}
    latencies: list[float] = []
    ordered = sorted(segments, key=lambda segment: (segment.start, segment.end))
    for index, segment in enumerate(ordered):
        if candidate_only and segment.role != "candidate":
            continue
        previous = ordered[index - 1] if index else None
        if previous is None or previous.role != "interviewer":
            continue
        gap = segment.start - previous.end
        if 0 <= gap <= 60:
            latencies.append(gap)
    return {
        "available": bool(latencies),
        "count": len(latencies),
        "mean_seconds": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "median_seconds": round(sorted(latencies)[len(latencies) // 2], 3)
        if latencies
        else None,
        "max_seconds": round(max(latencies), 3) if latencies else None,
    }


def has_any(text: str, patterns: Iterable[str]) -> bool:
    return any(re.search(pattern, text or "") for pattern in patterns)


def metric_number(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def build_calibration_signals(
    segments: list[Segment],
    boundaries: dict[str, Any],
    features: dict[str, Any],
) -> dict[str, Any]:
    """Create transparent local signals for small post-LLM score calibration."""
    stage_stats = {
        stage: features.get("by_stage", {}).get(stage, {}).get("transcript", {})
        for stage in STAGE_ORDER
    }
    slow_expression_stages: list[str] = []
    filler_ratios: dict[str, float | None] = {}
    max_gap_seconds = 0.0
    for stage, stats in stage_stats.items():
        chars = metric_number(stats.get("text_chars")) or 0.0
        cps = metric_number(stats.get("chars_per_second"))
        fillers = metric_number(stats.get("filler_count_total_auxiliary")) or 0.0
        gap = metric_number(stats.get("max_gap_seconds")) or 0.0
        max_gap_seconds = max(max_gap_seconds, gap)
        filler_ratios[stage] = round(fillers / chars, 4) if chars > 0 else None
        if chars >= 250 and cps is not None and cps < 2.8:
            slow_expression_stages.append(stage)

    teaching_start = float(boundaries.get("teaching", {}).get("start", 0.0))
    defense_start = float(boundaries.get("defense", {}).get("start", 0.0))
    scored_end = float(boundaries.get("excluded_after", defense_start))
    teaching_control_text = "".join(
        segment.text
        for segment in segments
        if teaching_start <= segment.start < scored_end
    )
    all_candidate_text = "".join(
        segment.text
        for segment in segments
        if segment.start < scored_end and segment.role == "candidate"
    )
    structured_text = features.get("by_stage", {}).get("structured_qa", {}).get("text", "")
    teaching_timeout = has_any(
        teaching_control_text,
        (r"试讲时间已到", r"时间已到", r"时间到", r"时间到了"),
    )
    defense_filler_ratio = filler_ratios.get("defense")
    high_defense_disfluency = (
        defense_filler_ratio is not None
        and defense_filler_ratio >= 0.06
        and "defense" in slow_expression_stages
    )

    professional_cues = {
        "career_planning": has_any(structured_text, (r"职业规划", r"职业发展", r"职业启航")),
        "school_context": has_any(structured_text, (r"规章制度", r"教学风格", r"学生氛围", r"资深", r"老教师", r"同事")),
        "professional_growth": has_any(structured_text, (r"专业知识", r"专业基础", r"教学方法", r"教学相长", r"业务能力")),
        "student_reason_analysis": has_any(structured_text, (r"成绩下降", r"下降的原因", r"听课状态", r"学习兴趣", r"家庭因素")),
        "collaboration": has_any(structured_text, (r"家长", r"家庭", r"家校", r"共同培育", r"各科老师", r"取得联系")),
        "reflection_improvement": has_any(structured_text, (r"反思", r"改进", r"调整")),
        "ethics_value_judgement": has_any(structured_text, (r"规章制度", r"公正", r"公平", r"平等", r"尊重", r"核实", r"师德", r"职业道德", r"道德情操")),
    }
    professional_detail_count = sum(1 for matched in professional_cues.values() if matched)
    organized_self_regulation = has_any(
        structured_text,
        (r"稍作思考", r"思考完毕", r"思考片刻"),
    ) and has_any(
        structured_text,
        (r"三个方面", r"三方面", r"从.{0,6}方面"),
    )

    severe_psych_expression_risk = bool(
        teaching_timeout
        and (
            len(slow_expression_stages) >= 2
            or max_gap_seconds >= 45
            or high_defense_disfluency
        )
    )
    return {
        "professional_detail_cues": professional_cues,
        "professional_detail_count": professional_detail_count,
        "strong_professional_detail_chain": professional_detail_count >= 5,
        "organized_self_regulation": organized_self_regulation,
        "explicit_teaching_timeout": teaching_timeout,
        "slow_expression_stages": slow_expression_stages,
        "max_gap_seconds": round(max_gap_seconds, 3),
        "filler_ratio_by_stage": filler_ratios,
        "high_defense_disfluency": high_defense_disfluency,
        "severe_psych_expression_risk": severe_psych_expression_risk,
        "plain_language_notes": [
            "职业认知的具体性看职业规划、学校情境、专业成长、学生原因分析、协同育人和反思改进是否形成链条。",
            "心理素质的风险信号看是否存在明确试讲超时、跨阶段慢速表达、超长断档、答辩迟疑密集和收束困难。",
            "这些信号只做小幅校准和证据边界说明，不替代转写语义与官方测评要素评分。",
        ],
    }


def resolve_ffmpeg() -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    return imageio_ffmpeg.get_ffmpeg_exe()


def extract_media_interval_to_wav(
    media_path: Path, start: float, end: float, output_path: Path
) -> None:
    ffmpeg = resolve_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError(
            "需要 ffmpeg 才能从音频/视频中抽取阶段音频；请安装 ffmpeg "
            "或 pip install imageio-ffmpeg。"
        )
    duration = max(0.0, end - start)
    if duration <= 0:
        raise ValueError("阶段音频片段时长必须大于 0。")
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 提取阶段音频失败：{result.stderr[-1000:]}")


def dbfs_from_rms(rms: int, sample_width: int) -> float:
    if rms <= 0:
        return -120.0
    max_possible = float(1 << (8 * sample_width - 1))
    return 20.0 * math.log10(rms / max_possible)


def percentile(values: list[float], percent: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def analyze_wav(
    wav_path: Path, include_intervals: list[tuple[float, float]] | None = None
) -> dict[str, Any]:
    frame_ms = 30
    silence_threshold_dbfs = -45.0
    long_silence_min_seconds = 0.6
    include_intervals = [
        (max(0.0, start), max(0.0, end))
        for start, end in (include_intervals or [])
        if end > start
    ]

    def included(midpoint: float) -> bool:
        if not include_intervals:
            return True
        return any(start <= midpoint <= end for start, end in include_intervals)

    with wave.open(str(wav_path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        total_frames = handle.getnframes()
        frame_size = max(1, int(sample_rate * frame_ms / 1000))
        duration = total_frames / sample_rate if sample_rate else 0.0
        db_values: list[float] = []
        zcr_values: list[float] = []
        voiced_flags: list[bool] = []
        frame_index = 0
        while True:
            frame = handle.readframes(frame_size)
            if not frame:
                break
            midpoint = (frame_index + 0.5) * frame_size / sample_rate
            frame_index += 1
            if not included(midpoint):
                continue
            rms = audioop.rms(frame, sample_width)
            db = dbfs_from_rms(rms, sample_width)
            samples_in_frame = max(1, len(frame) // (sample_width * channels))
            zero_crossings = audioop.cross(frame, sample_width)
            db_values.append(db)
            zcr_values.append(zero_crossings / samples_in_frame)
            voiced_flags.append(db > silence_threshold_dbfs)

    silence_runs: list[float] = []
    current_silence = 0
    for voiced in voiced_flags:
        if voiced:
            if current_silence:
                silence_runs.append(current_silence * frame_ms / 1000)
                current_silence = 0
        else:
            current_silence += 1
    if current_silence:
        silence_runs.append(current_silence * frame_ms / 1000)

    long_silences = [
        silence for silence in silence_runs if silence >= long_silence_min_seconds
    ]
    voiced_count = sum(1 for voiced in voiced_flags if voiced)
    voiced_ratio = voiced_count / len(voiced_flags) if voiced_flags else 0.0
    db_p10 = percentile(db_values, 0.1)
    db_p90 = percentile(db_values, 0.9)

    return {
        "source_duration_seconds": round(duration, 3),
        "analyzed_audio_seconds": round(len(db_values) * frame_ms / 1000, 3),
        "included_interval_count": len(include_intervals),
        "included_interval_seconds": round(
            sum(end - start for start, end in include_intervals), 3
        ),
        "sample_rate": sample_rate,
        "channels": channels,
        "frame_ms": frame_ms,
        "rms_db_mean": round(sum(db_values) / len(db_values), 3)
        if db_values
        else None,
        "rms_db_min": round(min(db_values), 3) if db_values else None,
        "rms_db_max": round(max(db_values), 3) if db_values else None,
        "rms_db_p10": round(db_p10, 3) if db_p10 is not None else None,
        "rms_db_p90": round(db_p90, 3) if db_p90 is not None else None,
        "dynamic_range_db_p90_minus_p10": round(db_p90 - db_p10, 3)
        if db_p10 is not None and db_p90 is not None
        else None,
        "voiced_ratio_by_energy": round(voiced_ratio, 3),
        "silence_ratio_by_energy": round(1.0 - voiced_ratio, 3),
        "silence_threshold_dbfs": silence_threshold_dbfs,
        "long_silence_count_ge_0_6s": len(long_silences),
        "long_silence_seconds_total": round(sum(long_silences), 3),
        "max_silence_seconds": round(max(silence_runs, default=0.0), 3),
        "zero_crossing_rate_mean": round(sum(zcr_values) / len(zcr_values), 4)
        if zcr_values
        else None,
        "warning": "音频特征仅作辅助证据，受设备距离、环境噪声、视频剪辑和静音阈值影响；不能单独证明心理状态。",
    }


def audio_feature_guide() -> dict[str, Any]:
    return {
        "rms_db_mean": {
            "meaning": "平均响度，数值越接近 0 dBFS 表示录到的声音越大。",
            "use": "可辅助判断声音是否稳定、是否过弱或过强；受麦克风距离和设备增益影响很大。",
        },
        "dynamic_range_db_p90_minus_p10": {
            "meaning": "响度动态范围，表示较大声和较小声片段之间的差异。",
            "use": "适度动态范围通常说明表达有起伏；过低可能是设备压缩或表达平直，过高也可能是噪声或距离变化。",
        },
        "silence_ratio_by_energy": {
            "meaning": "按能量阈值估计的静音比例。",
            "use": "可辅助观察是否存在大段无声，但阈值受环境底噪影响；正式停顿判断仍优先参考转写时间戳。",
        },
        "long_silence_count_ge_0_6s": {
            "meaning": "按音频能量检测到的 0.6 秒以上静音次数。",
            "use": "若明显偏高，可作为犹豫、卡顿或等待的辅助证据；若为 0，不代表没有停顿，可能是环境噪声或低阈值掩盖静音。",
        },
        "zero_crossing_rate_mean": {
            "meaning": "零交叉率，粗略反映音频高频成分、摩擦音和噪声比例。",
            "use": "只能作音质和发声特征参考，不直接对应自信、紧张或职业认同。",
        },
        "candidate_aligned": {
            "meaning": "只统计落在考生转写时间窗内的音频帧。",
            "use": "比整阶段音频更接近考生表现，可减少考官指令和场地声音对辅助指标的影响。",
        },
    }


def describe_loudness(mean_db: float | None) -> str:
    if mean_db is None:
        return "平均响度不可用。"
    if mean_db >= -24:
        return "考生时间窗内平均响度较高，录音中声音较清楚、有一定支撑。"
    if mean_db >= -31:
        return "考生时间窗内平均响度处于常见可听范围，未显示明显声音过弱。"
    return "考生时间窗内平均响度偏低，可能受距离、设备或发声强度影响。"


def describe_dynamic_range(dynamic_range: float | None) -> str:
    if dynamic_range is None:
        return "响度动态范围不可用。"
    if dynamic_range >= 22:
        return "响度动态范围较大，可能体现表达起伏，也可能包含距离变化或环境声影响。"
    if dynamic_range >= 12:
        return "响度动态范围适中，说明表达中有一定声音起伏。"
    return "响度动态范围较小，可能说明表达较平，也可能是设备压缩造成。"


def describe_silence(metrics: dict[str, Any]) -> str:
    silence_ratio = metrics.get("silence_ratio_by_energy")
    long_silence_count = metrics.get("long_silence_count_ge_0_6s")
    max_silence = metrics.get("max_silence_seconds")
    if silence_ratio is None:
        return "静音比例不可用。"
    if silence_ratio <= 0.02 and not long_silence_count:
        return (
            "音频能量层面未检测到明显长静音；停顿与卡顿仍应结合转写时间戳判断，"
            f"当前最大音频静音约 {max_silence} 秒。"
        )
    return (
        f"音频能量层面检测到静音比例约 {silence_ratio}，"
        f"0.6 秒以上静音 {long_silence_count} 次，最长约 {max_silence} 秒。"
    )


def interpret_audio_stage(stage: str, metrics: dict[str, Any]) -> dict[str, Any]:
    selected = metrics.get("candidate_aligned") or metrics
    mean_db = selected.get("rms_db_mean")
    dynamic_range = selected.get("dynamic_range_db_p90_minus_p10")
    zcr = selected.get("zero_crossing_rate_mean")
    stage_label = STAGE_LABELS[stage]
    readings = [
        describe_loudness(mean_db),
        describe_dynamic_range(dynamic_range),
        describe_silence(selected),
        f"零交叉率约 {zcr}，仅作为音质/高频成分参考，不直接推断心理状态。",
    ]
    if stage == "structured_qa":
        professional = (
            "结构化问答是职业认知主要证据；音频只能辅助观察表达是否清楚、稳定，"
            "不能替代对学生观、教师职责和从教意愿等语义内容的判断。"
        )
    elif stage == "teaching":
        professional = (
            "试讲音频可辅助观察教师角色中的课堂声音支撑和持续表达，"
            "但职业认同仍主要由教学语言、学生互动和反思意识等文本证据决定。"
        )
    else:
        professional = (
            "答辩音频对职业认同权重较低，主要用于观察追问压力下表达是否能维持。"
        )

    if selected.get("long_silence_count_ge_0_6s", 0) == 0:
        psychology = (
            f"{stage_label}中考生时间窗未检测到明显音频长静音，"
            "可轻度支持表达连续性；但填充词、转写长停顿和答题内容仍是更关键依据。"
        )
    else:
        psychology = (
            f"{stage_label}中检测到音频长静音，可能提示短暂停顿或组织语言压力；"
            "需结合转写中的语义衔接和实际题目难度综合判断。"
        )
    return {
        "feature_reading": readings,
        "professional_identity_impact": professional,
        "psychological_quality_impact": psychology,
        "scoring_caution": "音频指标只作低权重辅助证据；不得仅凭音量、静音或零交叉率判断职业认同、性格或心理状态。",
    }


def audio_features(
    audio_path: Path, intervals: dict[str, Any], segments: list[Segment]
) -> dict[str, Any]:
    temp_dir = tempfile.TemporaryDirectory(prefix="teacher_score_audio_")
    try:
        temp_path = Path(temp_dir.name)
        result: dict[str, Any] = {
            "available": True,
            "source": str(audio_path),
            "extractor": "ffmpeg",
            "note": "按阶段边界从音频/视频中抽取 16kHz 单声道 WAV 后计算能量、静音和音色粗特征；candidate_aligned 为按考生转写时间窗筛选后的辅助特征。",
            "feature_guide": audio_feature_guide(),
            "dimension_use_policy": {
                "professional_identity": "音频不直接证明职业认同，只能辅助判断表达清晰度、课堂声音支撑和稳定性；主要依据仍是语义证据。",
                "psychological_quality": "音频可辅助观察表达连续性、明显长静音和声音稳定性；必须与转写停顿、填充词、语义恢复和答辩表现合并判断。",
            },
        }
        for stage in STAGE_ORDER:
            start = max(0.0, float(intervals[stage]["start"]))
            end = float(intervals[stage]["end"])
            if end <= start:
                continue
            wav_path = temp_path / f"{stage}.wav"
            extract_media_interval_to_wav(audio_path, start, end, wav_path)
            stage_result = analyze_wav(wav_path)
            candidate_intervals = [
                (max(0.0, segment.start - start), max(0.0, segment.end - start))
                for segment in segments
                if segment.stage == stage and segment.role == "candidate"
            ]
            if candidate_intervals:
                stage_result["candidate_aligned"] = analyze_wav(
                    wav_path, candidate_intervals
                )
            stage_result["interpretation"] = interpret_audio_stage(stage, stage_result)
            result[stage] = stage_result
        return result
    finally:
        temp_dir.cleanup()


def build_local_psych_reference(
    segments: list[Segment],
    boundaries: dict[str, Any],
    audio_path: Path | None,
    require_audio: bool = False,
) -> dict[str, Any]:
    if psych_quality_eval is None:
        if require_audio:
            raise RuntimeError(
                "未能导入 psych_quality_eval.py，心理素质本地声学/行为辅助信号未生成："
                f"{PSYCH_QUALITY_IMPORT_ERROR}"
            )
        return {
            "available": False,
            "reason": (
                "未能导入 psych_quality_eval.py，心理素质本地声学/行为辅助信号未生成："
                f"{PSYCH_QUALITY_IMPORT_ERROR}"
            ),
        }
    try:
        return psych_quality_eval.evaluate_loaded_segments(
            segments,
            boundaries,
            audio_path,
            no_audio=audio_path is None,
            require_audio=require_audio,
        )
    except Exception as error:
        if require_audio:
            raise
        return {
            "available": False,
            "reason": f"psych_quality_eval 本地辅助信号生成失败：{error}",
        }


def build_local_evidence(
    segments: list[Segment],
    boundaries: dict[str, Any],
    audio_path: Path | None,
    require_audio: bool = False,
) -> dict[str, Any]:
    features: dict[str, Any] = {
        "by_stage": {},
        "response_latency": {},
        "audio": {"available": False, "reason": "未提供音频"},
        "local_psych_reference": {"available": False, "reason": "尚未生成"},
    }
    for stage in STAGE_ORDER:
        all_stage = stage_segments(segments, stage)
        candidate_stage = stage_segments(segments, stage, "candidate")
        selected = candidate_stage or all_stage
        features["by_stage"][stage] = {
            "label": STAGE_LABELS[stage],
            "transcript": transcript_features(selected),
            "transcript_all_speakers": transcript_features(all_stage),
            "text": format_segments(selected or all_stage),
            "text_all_speakers": format_segments(all_stage),
        }
        features["response_latency"][stage] = answer_latency_features(all_stage)
    features["post_teaching_defense_context"] = build_post_teaching_defense_context(
        segments
    )
    if audio_path:
        try:
            features["audio"] = audio_features(audio_path, boundaries, segments)
        except Exception as error:
            features["audio"] = {"available": False, "reason": str(error)}
    features["local_psych_reference"] = build_local_psych_reference(
        segments,
        boundaries,
        audio_path,
        require_audio=require_audio,
    )
    features["calibration_signals"] = build_calibration_signals(
        segments,
        boundaries,
        features,
    )
    return features


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"模型没有返回 JSON：{text[:500]}")
    value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("模型返回的 JSON 顶层不是对象。")
    return value


def model_call(
    *,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    temperature: float = 0.1,
    timeout: int = 120,
) -> dict[str, Any]:
    if requests is None:
        raise RuntimeError("请先安装 requests：pip install requests")
    url = base_url.rstrip("/") + "/chat/completions"
    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(user_payload, ensure_ascii=False),
                },
            ],
        },
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    return extract_json(content)


ROLE_IDENTIFICATION_SYSTEM = """你是教师资格面试转写的说话人角色识别专家。
请直接阅读带有 index、start、end、speaker、text 字段的转写 JSON，判断哪些片段属于考生、哪些片段属于考官。
判断依据包括：考官通常宣读题目、发出开始/结束指令、进行追问；考生通常连续回答结构化问题、完成较长试讲，并在答辩中回应追问。
speaker ID 只是一项辅助信息：如果同一个 speaker ID 混入了考生和考官话语，必须按具体话语内容逐片段识别，不得强行按 speaker ID 统一归类。
不得依据 speaker 编号大小、出现先后或发言时长单独下结论，必须结合具体话语内容、上下文衔接和面试流程判断。
candidate_segment_indexes 必须列出所有判断为考生发言的片段 index；未列出的片段将被程序视为考官发言。
只输出合法 JSON，不要输出 Markdown。"""


def infer_speaker_roles(
    segments: list[Segment],
    api_key: str,
    base_url: str,
    model: str,
) -> dict[str, Any]:
    """Use the language model to identify the candidate speaker from ASR JSON."""
    speaker_ids = sorted(
        {segment.speaker for segment in segments if segment.speaker is not None}
    )
    payload = {
        "task": "从转写 JSON 逐片段判断考生和考官；speaker ID可靠时可用于辅助，不可靠时根据话语内容判断。",
        "speaker_ids": speaker_ids,
        "speaker_id_count": len(speaker_ids),
        "transcript_segments": [
            {
                "index": index,
                "start": segment.start,
                "end": segment.end,
                "speaker": segment.speaker,
                "text": segment.text,
            }
            for index, segment in enumerate(segments)
        ],
        "requested_output": {
            "speaker_mapping_reliable": "true/false；同一ID混入不同角色时必须为false",
            "candidate_speaker": "ID映射可靠时填写考生speaker；不可靠时为null",
            "candidate_segment_indexes": ["所有考生发言片段的整数index"],
            "confidence": "高/中/低",
            "reason": "结合考官指令、结构化作答、连续试讲、答辩关系和speaker可靠性说明判断依据",
            "evidence": [
                {
                    "index": "片段index",
                    "speaker": "speaker ID",
                    "quote": "转写中的逐字原文",
                    "role_signal": "该原文为何体现考生或考官角色",
                }
            ],
        },
    }
    result = model_call(
        api_key=api_key,
        base_url=base_url,
        model=model,
        system_prompt=ROLE_IDENTIFICATION_SYSTEM,
        user_payload=payload,
        temperature=0.0,
    )
    raw_indexes = result.get("candidate_segment_indexes")
    if not isinstance(raw_indexes, list):
        raise ValueError("说话人角色识别模型未返回 candidate_segment_indexes 数组。")
    candidate_indexes: set[int] = set()
    for value in raw_indexes:
        try:
            index = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= index < len(segments):
            candidate_indexes.add(index)
    if not candidate_indexes:
        raise ValueError("说话人角色识别模型没有识别出任何考生发言片段。")

    assign_inferred_roles(segments, candidate_indexes)
    candidate_speakers = sorted(
        {
            segments[index].speaker
            for index in candidate_indexes
            if segments[index].speaker is not None
        }
    )
    result["available"] = True
    result["candidate_segment_indexes"] = sorted(candidate_indexes)
    result["candidate_segment_count"] = len(candidate_indexes)
    result["interviewer_segment_count"] = len(segments) - len(candidate_indexes)
    result["candidate_speakers_observed"] = candidate_speakers
    result["speaker_ids"] = speaker_ids
    result["assignment_policy"] = (
        "大模型直接读取转写 JSON 并逐片段识别角色；candidate_segment_indexes 标记为 candidate，其余片段标记为 interviewer。"
    )
    return result


EVIDENCE_SYSTEM = """你是中学教师资格面试的辅助评价专家。
你的任务是从提供的转写和本地客观特征中提取与指定评价维度有关的证据。
不要使用固定关键词计分。不要因为考生没有说出某个词就判定其缺失。
必须结合上下文判断含义，并区分正向表现、反向表现和证据不足。
停顿、填充词、语速、音高、音量只能作为辅助证据，不能单独证明性格或心理状态。
试讲阶段的音高和音量起伏常来自课堂强调、提问、反馈和模拟互动，不能按普通问答稳定性标准直接解释为情绪不稳。
若输入包含 local_psych_reference.llm_assistive_evidence，心理素质维度必须读取它，
优先使用其中的自然语言解释和 element_impact_summary，不要自行猜测原始指标含义；
但只能作为声学/行为辅助证据，不得替代语义内容判断。
不要评价外貌，不要诊断心理疾病，不要把一次口误直接等同于能力不足。
职业认知必须分别关注职业认同、职业道德、对待学生；
心理素质必须分别关注性格特征、情绪调控；
思维品质必须分别关注准确性、逻辑性、灵活性、创新性，并从结构化问答、试讲和答辩三个阶段综合取证。
若输入包含 post_teaching_defense_context，必须把答辩作为“试讲内容—考官提问—考生回答”的关联任务来读：
考官问题通常来自刚才的试讲，考生回答既要回应考官问题，也要解释、补充、修正或回扣自己的试讲内容。
资料中列出的表现要求是评价框架，不是关键词清单；必须结合上下文和跨阶段稳定性判断。
只输出合法 JSON，不要输出 Markdown。证据 quote 必须逐字取自输入文本，不能编造。"""

SCORE_SYSTEM = """你是中学教师资格面试的辅助评分专家。
你的任务是先对每个测评要素独立评分，再给出总体判断。
不要直接凭整体印象把所有考生评为“中档偏上”，必须比较每个要素的正向证据、限制性证据、证据覆盖度和跨阶段稳定性。
每个要素 score 必须使用 official_framework 中给出的本要素分值上限；如果 official_framework.element_max_scores 存在，score 不得超过对应 max_score；否则按0-5分评分，可以使用两位小数。
职业认知、心理素质的要素优档通常为4.5-5.0，中档通常为3.0-<4.5，差档通常为0-2.5；4.0-<4.5 属于中档上沿。
思维品质按采分点直接评分：思维缜密、富有条理最高3分；迅速准确理解和分析问题、看待问题全面且思维灵活、创新性解决思路各最高4分；最终分为四项相加，满分15分。
如果证据不足，不得把“未提及”直接当作负面表现；应降低 confidence，并在 reason 中说明证据边界。
职业认知要分别评分：职业认同、职业道德、对待学生；
心理素质要分别评分：性格特征、情绪调控；
思维品质要分别评分：思维缜密、富有条理；迅速准确理解和分析问题；看待问题全面、思维灵活；创新性解决问题的思路和方法。
低点、中点、高点基准仅用于校准整体分布：职业认知为3.5、4.0、4.5，心理素质为3.0、3.5、4.0，思维品质为7.5、9.0、10.5；不能把基准分当成所有考生的默认分。
3.0-4.0 是中档主体，必须拉开：3.0-3.29 表示刚达到合格或证据较弱，3.30-3.59 表示基本符合且有若干证据，3.60-3.99 表示证据较具体连贯但未达优档，4.00-4.29 表示中档上沿且明显好于基本合格。
4.5及以上必须有明显深入、具体、跨情境稳定的优秀证据；不得因为表达方向正确、态度积极或使用常见教育话术就给到优档。
思维品质的9.0-15.0按优档解释，6.0-<9.0按中档解释，0-<6.0按差档解释；资料中“优（10-9）”与满分15分、高点10.5存在冲突时，以official_framework.anchor_interpretation中的口径提示为准，并在reason中保留证据边界。
心理素质中，主动请求思考本身不是加分点；必须看请求思考后的回答是否清晰、完整、有效。若后续仍然长断档、表达破碎、答辩无效或收束仓促，应作为限制性证据。
心理素质中，能分点作答、能说完、能完成流程，只能说明有基本作答结构；如果内容组织浅、答辩无效、表达破碎或收束仓促，不得据此评为中档中上。
答辩追问必须看回答是否抓住核心和是否有效，不得把“能开口回应”直接等同于应变能力好。
答辩不是孤立文本。若提供 post_teaching_defense_context，评分时必须检查三方关系：试讲中考生讲了什么、考官基于试讲问了什么、考生回答是否同时贴合问题和自己的试讲内容。回答能解释教学意图、补充遗漏、修正试讲错误或把追问回扣到试讲设计，可作为正向证据；只泛泛回答、偏离问题或无法解释自己的试讲，应作为限制性证据。
音频、停顿、填充词只能低权重辅助，不能把响度、基频、静音或零交叉率直接等同于自信、紧张、职业认同或心理状态。
试讲阶段的音量和音高变化要按课堂表达解释，适度起伏可能体现教学语气和感染力，不得仅因试讲声学波动较大就降低心理素质分。
心理素质评分时，不会向你提供 local_psych_reference.final_score 或任何本地参考分；不得自行把声学/行为指标换算成分数。
如果 local_psych_reference.llm_assistive_evidence 已给出指标解释，必须按该解释使用指标；不要把裸数值自行解释成心理结论。
声学稳定、响应较快、应激变化小，只能说明没有明显失控；不能抵消内容无效、表达破碎、措施空泛或答辩收束失败带来的限制。
report_only_metrics 只用于复核和说明证据边界，不得作为加分或扣分依据；方向性辅助信号整体最多只能产生很小校正，且必须有语义证据相互印证。
如果 extracted_evidence 中 quote_verified=false 或证据不是候选人表达，只能作为证据边界说明，不能作为主要加分依据。
evidence 只能引用输入中的已验证 quote。只输出合法 JSON，不要输出 Markdown。
输出必须包含 element_scores 数组，每个官方测评要素恰好一项，字段为 element、score、level、confidence、reason、evidence；如该维度提供element_max_scores，可以同时返回max_score；还要包含 overall_observation、limitation、improvement。
模型可以返回 overall_score 作为参考，但程序会根据 element_scores 和权重重新计算最终总分。"""


DEFENSE_EFFECTIVENESS_SYSTEM = """你是中学教师资格面试答辩有效性分析专家。
你的任务不是重新评分，也不得修改任何维度分数；只分析答辩阶段回答是否有效。
重点看：是否直接回应考官问题、是否覆盖关键点、回答是否完整、是否存在模糊补救或表达破碎、对心理素质判断形成正向/限制性/中性证据。
答辩必须放在试讲之后理解：先看考生试讲内容，再看考官基于试讲提出的问题，最后看考生回答是否既贴合考官提问，也能解释、补充、修正或回扣自己的试讲内容。
必须结合答辩原文和已抽取证据判断。不要因为能开口、能分点或声音稳定就判定答辩有效；也不要因为一次口误直接判定无效。
引用 evidence quote 必须逐字取自答辩文本。只输出合法 JSON，不要输出 Markdown。
输出字段：direct_answer、question_answer_fit、teaching_alignment、key_points_covered、missing_or_weak_points、completeness、vagueness_or_broken_expression、effectiveness_level、impact_on_psychological_quality、evidence、limitations。"""


def compact_psych_reference_for_model(local: dict[str, Any]) -> dict[str, Any]:
    reference = local.get("local_psych_reference")
    if not isinstance(reference, dict):
        return {"available": False, "reason": "未生成心理素质本地方向性辅助信号。"}
    if not reference.get("available"):
        return {
            "available": False,
            "reason": reference.get("reason") or reference.get("result", {}).get("reason"),
            "warnings": reference.get("warnings", []),
        }
    assistive = reference.get("llm_assistive_evidence") or {}
    model_ready = assistive.get("for_model") or assistive
    return {
        "available": True,
        "audit_result_hidden_from_model": True,
        "audio_meta": reference.get("input", {}).get("audio_meta"),
        "llm_assistive_evidence": model_ready,
        "method": {
            "weight_policy": reference.get("method", {}).get("weight_policy"),
            "limitations": reference.get("method", {}).get("limitations"),
        },
    }


def local_features_for_model(dimension: str, local: dict[str, Any]) -> dict[str, Any]:
    if dimension == "thinking_quality":
        compact = dict(local)
        compact["audio"] = {
            "available": local.get("audio", {}).get("available", False),
            "note": "思维品质以转写文本、阶段、时间戳和候选人任务表现为主；音频只可作为表达连续性边界说明，不作为准确性、逻辑性、灵活性或创新性的核心证据。",
        }
        compact["local_psych_reference"] = {
            "available": False,
            "reason": "心理素质本地方向性辅助信号不用于思维品质评分。",
        }
        return compact
    if dimension != "psychological_quality":
        return local
    compact = dict(local)
    compact["audio"] = {
        "available": local.get("audio", {}).get("available", False),
        "note": "心理素质评分优先使用 local_psych_reference.llm_assistive_evidence 中的方向性声学/行为摘要；此处不重复提供粗略阶段音频全量指标。",
    }
    compact["local_psych_reference"] = compact_psych_reference_for_model(local)
    return compact


def stage_audio_features_for_model(
    dimension: str, local: dict[str, Any], stage: str
) -> dict[str, Any] | None:
    if dimension == "thinking_quality":
        return {
            "available": False,
            "note": "思维品质不使用阶段音频作为核心评分输入；请依据转写内容、阶段任务表现和时间戳观察表达组织。",
        }
    if dimension != "psychological_quality":
        audio = local.get("audio", {})
        return audio.get(stage) if isinstance(audio, dict) else None
    psych_ref = compact_psych_reference_for_model(local)
    stage_summaries = (
        psych_ref.get("llm_assistive_evidence", {})
        .get("stage_plain_summary", {})
    )
    if stage in stage_summaries:
        return {
            "source": "psych_quality_eval",
            "plain_language_reading": stage_summaries[stage],
        }
    return None


def dimension_payload(
    dimension: str, local: dict[str, Any], segments: list[Segment]
) -> dict[str, Any]:
    framework = SCORING_FRAMEWORK[dimension]
    if dimension == "professional_identity":
        stages = ("structured_qa", "teaching")
        focus = (
            "职业认知：职业认同、职业道德、对待学生；"
            "重点观察从教愿望、教师职责理解、师德判断，以及关爱学生、尊重学生、"
            "平等对待学生和关注学生成长。"
        )
    elif dimension == "psychological_quality":
        stages = STAGE_ORDER
        focus = (
            "心理素质：性格特征、情绪调控；重点观察积极开朗、自信、积极向上、"
            "坚定顽强、主动热情，以及有条不紊、冷静应变、客观看待问题和自我控制。"
        )
    elif dimension == "thinking_quality":
        stages = STAGE_ORDER
        focus = (
            "思维品质：准确性、逻辑性、灵活性、创新性；结构化问答主要观察理解分析和条理，"
            "试讲观察教学设计逻辑、课堂推进和根据反馈调整，答辩观察追问压力下能否抓住核心、"
            "补充修正并提出合理新思路；答辩必须同时检查是否回应考官问题、是否回扣或修正自己的试讲内容。"
        )
    else:
        raise KeyError(f"未知评分维度：{dimension}")
    stage_data = {
        stage: {
            "label": STAGE_LABELS[stage],
            "transcript": local["by_stage"][stage]["text"],
            "text_features": local["by_stage"][stage]["transcript"],
            "response_latency": local["response_latency"][stage],
            "audio_features": stage_audio_features_for_model(dimension, local, stage),
        }
        for stage in stages
    }
    payload = {
        "dimension": dimension,
        "official_framework": framework,
        "mid_band_calibration_guide": MID_BAND_CALIBRATION_GUIDE,
        "dimension_specific_scoring_calibration": DIMENSION_SCORING_CALIBRATION[dimension],
        "evaluation_focus": focus,
        "rules": [
            "结构化问答是职业认知的主要证据；试讲只作补充；答辩不作为职业认知主要证据。",
            "答辩可以作为心理素质的补充，重点观察面对学科追问时是否稳定和能否恢复。",
            "思维品质使用结构化问答、试讲和答辩三个阶段：结构化问答为主要证据，试讲和答辩验证逻辑迁移、灵活应变和创新方案。",
            "不得根据预设关键词出现与否评分。",
            "只引用候选人表达；speaker 角色已由前置大模型根据转写内容识别，不得把考官指令或提问当作候选人证据。",
            "评分使用本维度的低点、中点、高点基准，不套用另一维度的基准替代。",
            "quote_verified=false 的证据只能用于说明证据边界，不能作为主要加分依据。",
        ],
        "stages": stage_data,
    }
    if dimension == "psychological_quality":
        payload["local_psych_reference"] = compact_psych_reference_for_model(local)
        payload["post_teaching_defense_context"] = local.get(
            "post_teaching_defense_context"
        )
        payload["rules"].append(
            "local_psych_reference 只提供本地声学/行为方向性辅助信号；不得把它换算为心理素质分，也不能替代文本语义证据。"
        )
        payload["rules"].append(
            "答辩阶段要结合 post_teaching_defense_context 判断：考生回答是否回应考官基于试讲提出的问题，是否能解释、补充或修正自己的试讲内容；这只影响答辩有效性、应变和条理判断。"
        )
    if dimension == "thinking_quality":
        payload["post_teaching_defense_context"] = local.get(
            "post_teaching_defense_context"
        )
        payload["rules"].extend(
            [
                "思维品质不把声音大小、音高或情绪稳定性作为核心评分依据；表达停顿、迟疑和语速只能辅助说明条理性和作答边界。",
                "创新性只看具体、合理、可执行且和题目相关的新思路；不能把泛泛而谈的‘创新’二字当成得分证据。",
                "要区分学科知识错误、答非所问、逻辑断裂、角度单一、缺少新意等不同限制性证据。",
                "答辩评分必须使用 post_teaching_defense_context：先看试讲内容，再看考官问题，最后看考生回答是否同时贴合问题和自己的试讲；不能只根据候选人回答文本孤立判断。",
                "若考生能把答辩回答回扣到试讲设计、教学意图、活动安排或自己讲错/讲漏之处，并做出合理补充修正，可作为准确性、逻辑性和灵活性的正向证据；若不能解释试讲内容或偏离问题，应作为限制性证据。",
            ]
        )
    return payload


def extract_dimension_evidence(
    dimension: str,
    local: dict[str, Any],
    segments: list[Segment],
    api_key: str,
    base_url: str,
    model: str,
) -> dict[str, Any]:
    payload = dimension_payload(dimension, local, segments)
    payload["requested_output"] = {
        "positive_evidence": [
            {"stage": "structured_qa", "start": 0, "end": 0, "quote": "", "interpretation": ""}
        ],
        "negative_or_limiting_evidence": [
            {"stage": "structured_qa", "start": 0, "end": 0, "quote": "", "interpretation": ""}
        ],
        "cross_stage_observations": [],
        "evidence_limitations": [],
    }
    return model_call(
        api_key=api_key,
        base_url=base_url,
        model=model,
        system_prompt=EVIDENCE_SYSTEM,
        user_payload=payload,
    )


def verify_quote(quote: str, source_text: str) -> bool:
    quote_normalized = normalize_text(quote)
    source_normalized = normalize_text(source_text)
    return bool(quote_normalized) and quote_normalized in source_normalized


def verify_evidence_items(evidence: dict[str, Any], local: dict[str, Any]) -> dict[str, Any]:
    for key in ("positive_evidence", "negative_or_limiting_evidence"):
        items = evidence.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            stage = item.get("stage")
            quote = str(item.get("quote", ""))
            stage_data = local.get("by_stage", {}).get(stage, {})
            candidate_source = stage_data.get("text", "")
            all_speakers_source = stage_data.get("text_all_speakers", candidate_source)
            candidate_verified = verify_quote(quote, candidate_source)
            all_speakers_verified = verify_quote(quote, all_speakers_source)
            item["quote_verified"] = candidate_verified or all_speakers_verified
            if item["quote_verified"]:
                item["quote_source"] = (
                    "candidate" if candidate_verified else "all_speakers"
                )
    return evidence


def score_dimension(
    dimension: str,
    evidence: dict[str, Any],
    local: dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
) -> dict[str, Any]:
    framework = SCORING_FRAMEWORK[dimension]
    element_max_scores = framework.get("element_max_scores", {})
    payload = {
        "dimension": dimension,
        "official_framework": framework,
        "mid_band_calibration_guide": MID_BAND_CALIBRATION_GUIDE,
        "dimension_specific_scoring_calibration": DIMENSION_SCORING_CALIBRATION[dimension],
        "local_features": local_features_for_model(dimension, local),
        "extracted_evidence": evidence,
        "requested_output": {
            "element_scores": [
                {
                    "element": element,
                    "score": 0.0,
                    "max_score": element_max_scores.get(element, 5.0),
                    "level": "优/中/差",
                    "confidence": "高/中/低",
                    "reason": "针对该测评要素的综合判断",
                    "evidence": [
                        {
                            "stage": "结构化问答",
                            "start": 0,
                            "end": 0,
                            "quote": "只引用已有证据中的已验证原文",
                            "why_it_matters": "说明该证据如何支持或限制该要素判断",
                        }
                    ],
                }
                for element in framework["elements"]
            ],
            "overall_score": 0.0,
            "overall_observation": "概括各测评要素之间的差异和整体稳定性",
            "acoustic_behavior_consideration": "若为心理素质维度，说明声学/行为辅助证据如何校正或未校正要素评分；若为职业认知维度，可说明音频不作为主要依据。",
            "limitation": "一句话说明证据不足或音频环境限制",
            "improvement": "一句简短改进建议，可为空",
        },
    }
    result = model_call(
        api_key=api_key,
        base_url=base_url,
        model=model,
        system_prompt=SCORE_SYSTEM,
        user_payload=payload,
    )
    result["dimension"] = dimension
    result["evidence_review"] = evidence
    result = aggregate_element_scores(dimension, result)
    result = apply_dimension_score_calibration(dimension, result, local)
    return result


def analyze_defense_effectiveness(
    evidence: dict[str, Any],
    local: dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
) -> dict[str, Any]:
    defense = local.get("by_stage", {}).get("defense", {})
    transcript = defense.get("text") or ""
    if not transcript.strip():
        return {"available": False, "reason": "答辩阶段无可用考生转写。"}
    payload = {
        "purpose": "仅分析答辩回答有效性，不重新评分，不修改任何维度分数。",
        "stage": "defense",
        "transcript": transcript,
        "post_teaching_defense_context": local.get("post_teaching_defense_context"),
        "text_features": defense.get("transcript", {}),
        "response_latency": local.get("response_latency", {}).get("defense", {}),
        "psychological_evidence_review": evidence,
        "requested_output": {
            "direct_answer": {
                "level": "高/中/低",
                "reason": "是否直接回应考官追问的判断。",
            },
            "question_answer_fit": {
                "level": "高/中/低",
                "reason": "考生回答与考官具体问题之间的贴合程度。",
            },
            "teaching_alignment": {
                "level": "高/中/低",
                "reason": "考生回答与本人试讲内容、教学设计、活动安排或讲授错误之间的贴合程度。",
            },
            "key_points_covered": ["答辩中覆盖的关键点"],
            "missing_or_weak_points": ["未覆盖或薄弱之处"],
            "completeness": {
                "level": "完整/基本完整/不完整",
                "reason": "回答展开和收束是否完整。",
            },
            "vagueness_or_broken_expression": {
                "level": "无/轻微/明显",
                "markers": ["模糊、破碎、仓促或无效补救的表现"],
            },
            "effectiveness_level": "有效/基本有效/部分有效/无效",
            "impact_on_psychological_quality": "正向/中性/限制性，以及原因。",
            "evidence": [
                {
                    "start": 0,
                    "end": 0,
                    "quote": "逐字引用答辩文本",
                    "interpretation": "说明该证据如何影响答辩有效性判断。",
                }
            ],
            "limitations": "一句话说明证据边界。",
        },
    }
    result = model_call(
        api_key=api_key,
        base_url=base_url,
        model=model,
        system_prompt=DEFENSE_EFFECTIVENESS_SYSTEM,
        user_payload=payload,
    )
    result["available"] = True
    result["score_usage_policy"] = "观察字段，不参与本次维度分数计算。"
    return result


def dimension_max_score(dimension: str) -> float:
    return float(SCORING_FRAMEWORK[dimension].get("max_score", 5.0))


def element_max_score(dimension: str, element: str) -> float:
    framework = SCORING_FRAMEWORK[dimension]
    return float(framework.get("element_max_scores", {}).get(element, 5.0))


def clamp_score(value: Any, maximum: float = 5.0) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(max(0.0, min(float(maximum), number)), 2)


def score_level(score: float, dimension: str | None = None, element: str | None = None) -> str:
    if dimension == "thinking_quality":
        if element:
            maximum = element_max_score(dimension, element)
            ratio = score / maximum if maximum > 0 else 0.0
            if ratio >= 0.75:
                return "优"
            if ratio >= 0.5:
                return "中"
            return "差"
        if score >= 9.0:
            return "优"
        if score >= 6.0:
            return "中"
        return "差"
    if score >= 4.5:
        return "优"
    if score >= 3.0:
        return "中"
    return "差"


def get_element_score(
    result: dict[str, Any], dimension: str, element: str
) -> float | None:
    for item in result.get("element_scores", []):
        if isinstance(item, dict) and item.get("element") == element:
            return clamp_score(item.get("score"), element_max_score(dimension, element))
    return None


def apply_dimension_score_calibration(
    dimension: str,
    result: dict[str, Any],
    local: dict[str, Any],
) -> dict[str, Any]:
    """Apply transparent local score guards learned from calibration samples."""
    base_score = clamp_score(result.get("score"), dimension_max_score(dimension))
    if base_score is None:
        return result
    signals = local.get("calibration_signals", {})
    if not isinstance(signals, dict):
        return result

    calibrated = base_score
    adjustments: list[dict[str, Any]] = []

    def cap_score(limit: float, reason: str) -> None:
        nonlocal calibrated
        limit = min(limit, dimension_max_score(dimension))
        if calibrated > limit:
            adjustments.append(
                {
                    "type": "cap",
                    "from": calibrated,
                    "to": limit,
                    "reason": reason,
                }
            )
            calibrated = limit

    def raise_score(floor: float, reason: str) -> None:
        nonlocal calibrated
        floor = min(floor, dimension_max_score(dimension))
        if calibrated < floor:
            adjustments.append(
                {
                    "type": "floor",
                    "from": calibrated,
                    "to": floor,
                    "reason": reason,
                }
            )
            calibrated = floor

    if dimension == "professional_identity":
        ethics_score = get_element_score(result, dimension, "职业道德")
        detail_count = int(signals.get("professional_detail_count") or 0)
        strong_detail = bool(signals.get("strong_professional_detail_chain"))
        if bool(signals.get("severe_psych_expression_risk")):
            cap_score(
                3.3,
                "出现明确试讲超时且伴随慢速表达、超长断档或答辩迟疑密集，职业认知证据的完整呈现受到限制。",
            )
        if strong_detail:
            raise_score(
                3.75,
                "职业规划、学校情境、专业成长、学生原因分析、协同育人和反思改进形成较具体证据链，避免被压在中档低点。",
            )
        elif ethics_score is not None and ethics_score <= 3.5 and detail_count <= 3:
            cap_score(
                3.5,
                "职业道德证据偏间接，且职业认知具体证据链不足，泛化表态不宜进入中档上沿。",
            )
    elif dimension == "psychological_quality":
        if bool(signals.get("severe_psych_expression_risk")):
            cap_score(
                3.1,
                "明确试讲超时并伴随跨阶段慢速表达、超长断档或答辩迟疑密集，显示压力下组织和收束能力偏弱。",
            )
        elif bool(signals.get("organized_self_regulation")):
            raise_score(
                3.6,
                "主动请求短暂思考后能按多方面框架作答，属于有条理和自控的正向证据。",
            )

    calibrated = clamp_score(calibrated, dimension_max_score(dimension))
    if not adjustments or calibrated is None:
        return result

    result["score"] = calibrated
    result["level"] = score_level(calibrated, dimension)
    breakdown = result.setdefault("scoring_breakdown", {})
    breakdown["pre_calibration_score"] = base_score
    breakdown["calibration_adjustments"] = adjustments
    breakdown["calibration_policy"] = (
        "基于本地可解释信号做小幅封顶或托底；不使用考生编号，也不直接写入真实分数。"
    )
    breakdown["final_score"] = calibrated
    return result


def aggregate_element_scores(dimension: str, result: dict[str, Any]) -> dict[str, Any]:
    """Compute the final dimension score from independently scored elements."""
    framework = SCORING_FRAMEWORK[dimension]
    expected = list(framework["elements"])
    dimension_max = dimension_max_score(dimension)
    element_max_scores = {
        element: element_max_score(dimension, element) for element in expected
    }
    raw_items = result.get("element_scores")
    items_by_name: dict[str, dict[str, Any]] = {}
    if isinstance(raw_items, list):
        for item in raw_items:
            if isinstance(item, dict):
                name = str(item.get("element", "")).strip()
                if name and name not in items_by_name:
                    items_by_name[name] = item

    normalized_items: list[dict[str, Any]] = []
    missing: list[str] = []
    weights = framework.get("weights", {})
    weighted_total = 0.0
    weight_total = 0.0
    for element in expected:
        item = items_by_name.get(element)
        score = clamp_score(item.get("score"), element_max_scores[element]) if item else None
        if score is None:
            missing.append(element)
            continue
        weight = float(weights.get(element, 1.0))
        weighted_total += score * weight
        weight_total += weight
        normalized = dict(item)
        normalized["element"] = element
        normalized["score"] = score
        normalized["max_score"] = element_max_scores[element]
        normalized["level"] = score_level(score, dimension, element)
        normalized_items.append(normalized)

    model_score = clamp_score(
        result.get("overall_score", result.get("score")), dimension_max
    )
    result["model_score_reference"] = model_score
    result["model_level_reference"] = str(result.get("level", "未判定"))
    result["element_scores"] = normalized_items
    if missing or weight_total == 0:
        result["scoring_warning"] = (
            "模型未完整返回所有测评要素分数，最终分数暂使用模型总体分数；"
            f"缺失要素：{', '.join(missing) if missing else '无'}。"
        )
        result["score"] = model_score
        result["level"] = score_level(model_score, dimension) if model_score is not None else str(result.get("level", "未判定"))
        return result

    if "element_max_scores" in framework:
        final_score = round(sum(item["score"] for item in normalized_items), 2)
        aggregation_method = (
            "各采分点按官方分值上限直接相加并保留两位小数；未使用模型总体分覆盖。"
        )
        weight_policy = "思维品质采分点为3+4+4+4，总分15分。"
        weighted_reference = final_score
    else:
        final_score = round(weighted_total / weight_total, 2)
        aggregation_method = (
            "各测评要素分数按暂定权重加权平均并保留两位小数；未使用模型总体分数覆盖。"
        )
        weight_policy = "用户资料未提供具体权重，本轮暂按等权处理，后续可替换为正式权重。"
        weighted_reference = round(weighted_total / weight_total, 4)
    result["score"] = final_score
    result["level"] = score_level(final_score, dimension)
    result["scoring_breakdown"] = {
        "method": aggregation_method,
        "weights": {element: weights.get(element, 1.0) for element in expected},
        "element_max_scores": element_max_scores,
        "dimension_max_score": dimension_max,
        "weight_policy": weight_policy,
        "weighted_score_before_rounding": weighted_reference,
        "final_score": final_score,
    }
    if dimension == "thinking_quality":
        if 8.0 < final_score < 9.0:
            result["scoring_breakdown"]["boundary_note"] = (
                "分数位于中档上沿并接近优档起点9.0；资料中的优档区间与15分制存在口径冲突，建议人工复核边界样本。"
            )
        elif 5.0 < final_score < 6.0:
            result["scoring_breakdown"]["boundary_note"] = (
                "分数位于差档上沿并接近中档起点6.0；建议复核是否存在被ASR或阶段切分遗漏的有效思维证据。"
            )
    elif 4.0 < final_score < 4.5:
        result["scoring_breakdown"]["boundary_note"] = (
            "分数位于官方中档上限4.0与优档起点4.5之间，按中档标记并提示接近优档。"
        )
    elif 2.5 < final_score < 3.0:
        result["scoring_breakdown"]["boundary_note"] = (
            "分数位于官方差档上限2.5与中档起点3.0之间，按差档标记并提示接近中档。"
        )
    return result


def normalize_score_result(result: dict[str, Any]) -> dict[str, Any]:
    dimension = str(result.get("dimension", ""))
    maximum = dimension_max_score(dimension) if dimension in SCORING_FRAMEWORK else 5.0
    result["score"] = clamp_score(result.get("score"), maximum)
    if result["score"] is None:
        framework = SCORING_FRAMEWORK.get(dimension, {})
        anchors = framework.get("score_anchors", {})
        result["score"] = float(anchors.get("middle", maximum / 2.0))
        result["score_warning"] = "模型未返回有效分数，使用中性占位分；需人工复核。"
    result["level"] = score_level(result["score"], dimension) if dimension in SCORING_FRAMEWORK else str(result.get("level", "未判定"))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", required=True, type=Path, help="讯飞转写 JSON")
    parser.add_argument("--audio", type=Path, help="可选音频或视频文件，支持 ffmpeg 可读取的格式")
    parser.add_argument(
        "--require-audio-features",
        action="store_true",
        help="传入 --audio 时，如果音频特征提取失败则直接报错，避免静默跳过。",
    )
    parser.add_argument(
        "--segments",
        type=Path,
        help="可选阶段切分结果 segments.json；包含 part1_structured_qa、part2_teaching_demo、part3_defense_qa",
    )
    parser.add_argument("--output", type=Path, default=Path("teacher_interview_report.json"))
    parser.add_argument("--api-key", default=os.getenv("DEEPSEEK_API_KEY"))
    parser.add_argument("--base-url", default=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--model", default=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    parser.add_argument("--no-llm", action="store_true", help="只输出阶段和本地特征，不调用大模型")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.transcript.exists():
        raise SystemExit(f"找不到转写文件：{args.transcript}")
    if args.audio and not args.audio.exists():
        raise SystemExit(f"找不到音频文件：{args.audio}")
    if args.segments and not args.segments.exists():
        raise SystemExit(f"找不到阶段切分文件：{args.segments}")

    segments = load_segments(args.transcript)
    if not args.no_llm and not args.api_key:
        raise SystemExit("缺少 DeepSeek API Key，请设置 DEEPSEEK_API_KEY 或传入 --api-key。")

    if args.no_llm:
        role_identification = {
            "available": False,
            "candidate_speaker": None,
            "candidate_segment_indexes": [],
            "confidence": "低",
            "reason": "--no-llm 模式不调用说话人角色识别模型。",
        }
    else:
        role_identification = infer_speaker_roles(
            segments,
            args.api_key,
            args.base_url,
            args.model,
        )

    if args.segments:
        boundaries = apply_segments_file({}, args.segments)
    else:
        boundaries = detect_boundaries(segments)
    assign_stages(segments, boundaries)
    local = build_local_evidence(
        segments,
        boundaries,
        args.audio,
        require_audio=args.require_audio_features,
    )
    if (
        args.audio
        and args.require_audio_features
        and not local.get("audio", {}).get("available")
    ):
        raise SystemExit(f"音频特征提取失败：{local['audio'].get('reason')}")

    report: dict[str, Any] = {
        "method": {
            "main_evidence": "文本语义 + 阶段/时间戳 + 大模型从转写JSON识别的说话人角色 + 本地音频/文本客观特征 + 心理素质方向性声学/行为辅助信号",
            "speaker_role_policy": "前置大模型直接读取带 speaker 的转写 JSON 并逐片段识别 candidate/interviewer；speaker ID仅作辅助，无需外部角色映射文件。",
            "visual_evidence": "未启用；截图应作为低权重辅助证据，不直接判断人格",
            "scoring": "大模型分别评估各测评要素，程序按维度规则汇总：职业认知和心理素质按要素均分汇总，思维品质按3+4+4+4采分点相加为15分；官方优/中/差三档标准和维度专属低点、中点、高点基准用于校准与解释",
            "scoring_framework": SCORING_FRAMEWORK,
            "keyword_policy": "不使用预设关键词出现与否作为得分条件",
            "psych_local_reference_policy": "psych_quality_eval.py 生成的本地审计参考分不进入 DeepSeek 输入；模型只接收方向、置信度、最多影响幅度和使用限制等声学/行为辅助信号。",
            "thinking_quality_policy": "思维品质使用结构化问答、试讲、答辩三个阶段的候选人转写、自动识别角色和时间戳；音频不作为准确性、逻辑性、灵活性、创新性的核心证据。",
            "excluded_content": "面试结束后的考官复盘和闲聊不进入评分",
        },
        "input": {
            "transcript": str(args.transcript),
            "audio": str(args.audio) if args.audio else None,
            "segments": str(args.segments) if args.segments else None,
            "model": None if args.no_llm else args.model,
        },
        "speaker_role_identification": role_identification,
        "boundaries": boundaries,
        "segments": [asdict(segment) for segment in segments],
        "local_features": local,
        "evaluations": {},
    }
    speaker_ids = {segment.speaker for segment in segments if segment.speaker is not None}
    if not any(segment.role == "candidate" for segment in segments):
        report["warnings"] = [
            "转写中的 speaker 不足以自动区分考生和考官；候选人专属文本、响应延迟和对话配对结果不可用。",
        ]
    if len(speaker_ids) <= 1:
        report.setdefault("warnings", []).append(
            "当前转写中的 speaker ID 不足以区分说话人；角色由大模型根据逐片段话语内容和面试流程识别。",
        )

    if not args.no_llm:
        for dimension in (
            "professional_identity",
            "psychological_quality",
            "thinking_quality",
        ):
            evidence = extract_dimension_evidence(
                dimension,
                local,
                segments,
                args.api_key,
                args.base_url,
                args.model,
            )
            evidence = verify_evidence_items(evidence, local)
            result = score_dimension(
                dimension,
                evidence,
                local,
                args.api_key,
                args.base_url,
                args.model,
            )
            if dimension == "psychological_quality":
                try:
                    result["defense_effectiveness"] = analyze_defense_effectiveness(
                        evidence,
                        local,
                        args.api_key,
                        args.base_url,
                        args.model,
                    )
                except Exception as error:
                    result["defense_effectiveness"] = {
                        "available": False,
                        "reason": f"答辩有效性分析失败：{error}",
                        "score_usage_policy": "观察字段，不参与本次维度分数计算。",
                    }
            report["evaluations"][dimension] = normalize_score_result(result)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(f"已生成：{args.output}")
    if args.no_llm:
        print("当前为 --no-llm 模式，仅生成阶段划分和本地特征。")
    else:
        print("已完成三个维度的证据抽取和分级评分。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit("已取消。")
    except Exception as error:
        print(f"运行失败：{error}", file=sys.stderr)
        raise SystemExit(1)
