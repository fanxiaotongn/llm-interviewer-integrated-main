"""Explain clip/source time and reject observations that confuse the two clocks."""

from __future__ import annotations

import copy
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Callable


class ClipTimeError(ValueError):
    """A media-time refusal was not resolved; retain the responses for inspection."""

    def __init__(self, message: str, responses: list[Any], duration_check: dict[str, Any]):
        super().__init__(message)
        self.responses = responses
        self.duration_check = duration_check


def clip_time_instruction(unit: dict[str, Any], *, keyframes: bool = False) -> str:
    start, end = float(unit["start"]), float(unit["end"])
    duration = end - start
    if not all(math.isfinite(x) for x in (start, end)) or duration <= 0:
        raise ValueError("教学单元起止时间无效")
    mapping = (
        f"原视频位置：{start:.2f}—{end:.2f}秒，仅用于来源定位。"
        f"证据时间仍按原视频时间填写；原视频时间＝{start:.2f}＋切片内部时间。"
    )
    if keyframes:
        return (
            "上传的是该教学单元的关键帧，请直接观察图中可见内容，不要在图片中寻找原视频时间段。"
            + mapping
            + "静态图片不能证明整个单元的持续动作；无法判断连续行为时说明限制。"
        )
    return (
        "上传的是已截取的媒体，请观察或听取整个片段。"
        f"切片内部从0秒开始，按截取边界计算的预计长度为{duration:.2f}秒。"
        + mapping
        + "不要在切片内部寻找原视频起点，不得仅因原视频时间超过切片时长而判定无法观察或听取。"
        "转录和客观指标中的时间也是原视频时间。"
    )


def has_clip_time_refusal(value: Any) -> bool:
    """Recognize an explicit temporal refusal, not genuine occlusion or inaudibility."""
    if isinstance(value, dict):
        return any(has_clip_time_refusal(item) for item in value.values())
    if isinstance(value, list):
        return any(has_clip_time_refusal(item) for item in value)
    if not isinstance(value, str):
        return False
    refused = bool(re.search(r"无法|不能|看不到|听不到|不可见|cannot|unable", value, re.I))
    # Inspect individual statements so unrelated limitations do not combine into a refusal.
    for sentence in re.split(r"[。\n]", value):
        if (re.search(r"视频|音频|切片|片段|关键帧|video|audio|clip", sentence, re.I)
                and re.search(r"时间|时长|秒|timestamp|duration|time", sentence, re.I)
                and re.search(r"超出|超过|不包含|不符|不匹配|不一致|out of range|exceed|mismatch|does not contain", sentence, re.I)
                and (refused or re.search(r"超出.*时长|out of range", sentence, re.I))):
            return True
    return False


def check_clip_duration(path: str | None, unit: dict[str, Any]) -> dict[str, Any]:
    """Probe locally only after a temporal refusal; never infer a valid clip on failure."""
    expected = float(unit["end"]) - float(unit["start"])
    if not path or not Path(path).is_file():
        return {"status": "unverified", "reason": "缺少可核对的媒体切片", "expected_seconds": expected}
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=20, check=True,
        )
        actual = float(json.loads(result.stdout)["format"]["duration"])
        if not math.isfinite(actual) or actual <= 0:
            raise ValueError("无有效时长")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return {"status": "unverified", "reason": "本地无法确认切片时长", "expected_seconds": expected}
    # Stream-copy cuts may include a small keyframe/packet boundary difference.
    tolerance = max(1.0, min(3.0, expected * 0.01))
    return {"status": "matched" if abs(actual - expected) <= tolerance else "mismatch",
            "expected_seconds": expected, "actual_seconds": actual, "tolerance_seconds": tolerance}


def observe_clip(
    model_call: Callable, system: str, content: list[dict[str, Any]], env_file: Path | None,
    unit: dict[str, Any], media_path: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normal calls run once; an explicit time refusal gets at most one correction."""
    value, usage = model_call(system, content, env_file)
    if not has_clip_time_refusal(value):
        return value, usage
    original = copy.deepcopy(value)
    check = check_clip_duration(media_path, unit)
    if check["status"] != "matched":
        raise ClipTimeError("模型因时间范围拒绝观察；切片时长不符或尚未核实，不能作为有效观察进入评分", [original], check)
    correction = (
        "上次把原视频时间与切片内部时间混淆了。"
        f"本地已核对：上传切片实际时长{check['actual_seconds']:.2f}秒，"
        f"与预计长度{check['expected_seconds']:.2f}秒相符。"
        "请重新观察本次上传媒体本身，不要在切片中寻找原视频起点。"
        "证据仍用原视频时间；真正遮挡、模糊、听不清或静态图不能判断的行为仍如实说明，不得补造观察。"
        "返回原要求的完整JSON结构。"
    )
    corrected_content = copy.deepcopy(content) + [{"type": "text", "text": correction}]
    try:
        repaired, repair_usage = model_call(system, corrected_content, env_file)
    except Exception as error:
        raise ClipTimeError("时间理解纠正请求失败：" + type(error).__name__, [original], check) from error
    if has_clip_time_refusal(repaired):
        raise ClipTimeError("一次纠正后仍混淆原视频与切片时间，取证失败", [original, repaired], check)
    return repaired, {"initial": usage, "clip_time_repair": repair_usage,
                      "duration_check": check, "rejected_observation": original}
