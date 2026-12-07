"""Agent3：多模态仪态仪表输入准备。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents.context import build_multimodal_inputs
from agents.qwen_client import call_json, file_as_data_url
from scoring.agent_scorer import load_scoring_rubric, score_module
from agents.media_observation import normalize
from agents.media_clip_time import ClipTimeError, clip_time_instruction, observe_clip


# 留出请求 JSON 的余量；服务端对单个 base64 字符串的上限为 28,000,000 字符。
MAX_INLINE_VIDEO_CHARS = 27_000_000


def _media_content(unit: dict[str, Any], *, force_keyframes: bool = False) -> tuple[list[dict[str, Any]], str]:
    video = unit.get("video")
    if not force_keyframes and video and Path(video).is_file():
        encoded_size = 4 * ((Path(video).stat().st_size + 2) // 3) + 64
        if encoded_size <= MAX_INLINE_VIDEO_CHARS:
            return [{"type": "video_url", "video_url": {"url": file_as_data_url(video)}}], "video"
    frames = []
    for frame in unit.get("frames", []):
        frame_path = frame.get("path") if isinstance(frame, dict) else frame
        if frame_path and Path(frame_path).is_file():
            if isinstance(frame, dict) and isinstance(frame.get("timestamp"), (int, float)):
                frames.append({"type": "text", "text": f"以下关键帧对应原视频{frame['timestamp']:.2f}秒。"})
            frames.append({"type": "image_url", "image_url": {"url": file_as_data_url(frame_path)}})
    if frames:
        return frames, "keyframes_due_to_video_size" if video and Path(video).is_file() else "keyframes"
    raise ValueError("没有可用的视频或关键帧，无法观察仪态仪表")


def build_observation_prompt() -> str:
    rubric = load_scoring_rubric("appearance")
    criteria = [
        {
            "dimension_id": row["dimension_id"],
            "dimension_name": row["id"],
            "observable_indicators": row["observable_indicators"],
        }
        for row in rubric["dimensions"]
    ]
    return ("请观察教学组织单元视频或关键帧，依据以下可观察指标提取仪态仪表证据。"
            "只描述事实，不评分、不定档。姿态、眼神和手势只归教态举止维度。"
            "看不清标记 insufficient；每条证据注明 unit_id、绝对时间和具体观察。\n"
            + json.dumps(criteria, ensure_ascii=False, indent=2)
            + '\n严格返回此结构，不返回分数：'
            + json.dumps({'evidence_list': [{'dimension_id': 'appearance_dress_2|appearance_behavior_3',
                'absolute_time': '整段面试中的绝对起止秒数', 'observation': '实际可见事实'}]}, ensure_ascii=False))


def prepare(facts: dict[str, Any] | Path) -> dict[str, Any]:
    if isinstance(facts, Path):
        facts = json.loads(facts.read_text(encoding="utf-8"))
    return {"prompt": build_observation_prompt(), "inputs": build_multimodal_inputs(facts, "appearance")}


def extract(facts: dict[str, Any] | Path, env_file: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prepared = prepare(facts)
    results: list[dict[str, Any]] = []
    usage: dict[str, Any] = {"calls": 0}
    for unit in prepared["inputs"].get("units", []):
        input_mode = "unavailable"
        unit_call_count = 0
        attempt_usage: list[dict[str, Any]] = []
        def counted_call(system, content, env):
            nonlocal unit_call_count
            unit_call_count += 1
            try:
                value, detail = call_json(system, content, env)
            except Exception as error:
                attempt_usage.append({"status": "error", "error_type": type(error).__name__})
                raise
            attempt_usage.append(detail)
            return value, detail
        try:
            content, input_mode = _media_content(unit)
            timing = clip_time_instruction(unit, keyframes=input_mode != "video")
            content.append({"type": "text", "text": f"{prepared['prompt']}\nunit_id={unit.get('unit_id')}\n{timing}只输出 JSON。"})
            try:
                parsed, call_usage = observe_clip(counted_call, "你是客观的教学视频观察员，只输出合法 JSON。",
                                                  content, env_file, unit, unit.get("video"))
            except Exception as video_error:
                if isinstance(video_error, ClipTimeError) or input_mode != "video" or not unit.get("frames"):
                    raise
                content, _ = _media_content(unit, force_keyframes=True)
                input_mode = "keyframes_after_video_error"
                content.append({"type": "text", "text": f"{prepared['prompt']}\nunit_id={unit.get('unit_id')}\n{clip_time_instruction(unit, keyframes=True)}只输出 JSON。"})
                parsed, call_usage = observe_clip(counted_call, "你是客观的教学视频观察员，只输出合法 JSON。",
                                                  content, env_file, unit, unit.get("video"))
                call_usage = {**call_usage, "video_fallback": type(video_error).__name__}
        except Exception as error:
            parsed = {"status": "error", "error": str(error)}
            call_usage = {"error": str(error), "attempts": attempt_usage}
            if isinstance(error, ClipTimeError):
                parsed["rejected_observations"] = error.responses
                call_usage["duration_check"] = error.duration_check
        parsed = normalize('appearance', parsed, unit)
        row = {"unit_id": unit.get("unit_id"), "input_mode": input_mode, "observation": parsed}
        results.append(row)
        if isinstance(facts, dict) and facts.get('_agent_output_root'):
            artifact = Path(facts['_agent_output_root']) / 'agent3_observations' / (str(unit['unit_id']) + '.json')
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text(json.dumps({'result': row, 'usage': call_usage}, ensure_ascii=False, indent=2), encoding='utf-8')
        usage["calls"] += unit_call_count
        usage.setdefault("details", []).append(call_usage)
    return results, usage


def score(evidence: list[dict[str, Any]], env_file: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """根据 Agent3 的视频观察证据评分。"""
    return score_module("appearance", evidence, env_file)

