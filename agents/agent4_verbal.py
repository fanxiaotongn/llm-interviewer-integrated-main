"""Agent4：多模态言语表达输入准备。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents.context import build_multimodal_inputs
from agents.qwen_client import call_json, file_as_audio_data
from scoring.agent_scorer import load_scoring_rubric, score_module
from agents.media_observation import normalize
from agents.media_clip_time import ClipTimeError, clip_time_instruction, observe_clip


def build_observation_prompt() -> str:
    rubric = load_scoring_rubric("verbal")
    criteria = [
        {
            "dimension_id": row["dimension_id"],
            "dimension_name": row["id"],
            "observable_indicators": row["observable_indicators"],
            "uses_acoustic_features": row["uses_acoustic_features"],
        }
        for row in rubric["dimensions"]
    ]
    return ("请听取教学组织单元音频并结合转写、客观指标提取言语表达证据。"
            "只描述可核查事实，不评分、不定档。留白只作辅助，不能因为留白少单独判负。"
            "禁止使用视觉证据；听不清标记 insufficient。每条证据注明 unit_id、绝对时间。\n"
            + json.dumps(criteria, ensure_ascii=False, indent=2)
            + '\n严格返回此结构，不返回分数：'
            + json.dumps({'dimension_evidence': [{'dimension_id': 'verbal_clarity_accuracy_speed_8|verbal_interaction_affinity_7',
                'evidence_items': [{'timestamp': '整段面试中的绝对起止秒数', 'observation': '实际听到的事实',
                                    'indicator': '对应观察指标'}]}]}, ensure_ascii=False))


def prepare(facts: dict[str, Any] | Path) -> dict[str, Any]:
    if isinstance(facts, Path):
        facts = json.loads(facts.read_text(encoding="utf-8"))
    return {"prompt": build_observation_prompt(), "inputs": build_multimodal_inputs(facts, "verbal")}


def extract(facts: dict[str, Any] | Path, env_file: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prepared = prepare(facts)
    results: list[dict[str, Any]] = []
    usage: dict[str, Any] = {"calls": 0}
    for unit in prepared["inputs"].get("units", []):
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
        content: list[dict[str, Any]] = []
        audio = unit.get("audio")
        if audio and Path(audio).exists():
            content.append({
                "type": "input_audio",
                "input_audio": {
                    "data": file_as_audio_data(audio),
                    "format": "wav",
                },
            })
        text = "\n".join([
            prepared["prompt"],
            f"unit_id={unit.get('unit_id')}",
            clip_time_instruction(unit),
            "对应转录文本：",
            str(unit.get("transcript", "")),
            "该单元客观测量（仅辅助判断，不机械扣分）：",
            json.dumps(unit.get("measurements", {}), ensure_ascii=False),
            "只输出 JSON。",
        ])
        content.append({"type": "text", "text": text})
        try:
            parsed, call_usage = observe_clip(counted_call, "你是客观的教学语言观察员，只输出合法 JSON。",
                                              content, env_file, unit, audio)
        except Exception as error:
            parsed = {"status": "error", "error": str(error)}
            call_usage = {"error": str(error), "attempts": attempt_usage}
            if isinstance(error, ClipTimeError):
                parsed["rejected_observations"] = error.responses
                call_usage["duration_check"] = error.duration_check
        parsed = normalize('verbal', parsed, unit)
        row = {"unit_id": unit.get("unit_id"), "observation": parsed}
        results.append(row)
        if isinstance(facts, dict) and facts.get('_agent_output_root'):
            artifact = Path(facts['_agent_output_root']) / 'agent4_observations' / (str(unit['unit_id']) + '.json')
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text(json.dumps({'result': row, 'usage': call_usage}, ensure_ascii=False, indent=2), encoding='utf-8')
        usage["calls"] += unit_call_count
        usage.setdefault("details", []).append(call_usage)
    return results, usage


def score(evidence: list[dict[str, Any]], env_file: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """根据 Agent4 的音频和转录观察证据评分。"""
    return score_module("verbal", evidence, env_file)

