"""单次文本模型调用的教学事件语义归并。

本模块不发送视频、音频或图片，只发送规则事件初稿中的时间和转写文本。
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from copy import deepcopy
from pathlib import Path
from typing import Any

from preprocessing.prepare_dataset import EVENT_TYPES


JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def load_env(path: Path | None) -> None:
    if not path or not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def parse_json(text: str) -> dict[str, Any]:
    value = text.strip()
    fenced = JSON_FENCE.search(value)
    if fenced:
        value = fenced.group(1).strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("semantic segmentation result must be a JSON object")
    return parsed


def call_text_model(prompt_file: Path, env_file: Path | None = None) -> tuple[str, dict[str, Any]]:
    load_env(env_file)
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not configured; semantic call was not made")
    base_url = os.getenv(
        "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
    ).rstrip("/")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    prompt = json.loads(prompt_file.read_text(encoding="utf-8"))
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ],
        "temperature": 0.0,
        "stream": False,
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=int(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "300"))) as response:
        body = json.loads(response.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    usage = body.get("usage", {})
    return str(content), usage


def repair_missing_short_turns(parsed: dict[str, Any], draft: dict[str, Any]) -> dict[str, Any]:
    """Attach only isolated acknowledgement words omitted by the model.

    Substantive omitted speech is deliberately left for manual review; this
    repair cannot create a new semantic event or invent transcript content.
    """
    rows = parsed.get("events")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return parsed
    items = {item["index"]: item for event in draft.get("events", [])
             for item in event.get("transcript_items", [])}
    try:
        used = {int(index) for row in rows for index in row.get("item_indices", [])}
    except (TypeError, ValueError):
        return parsed
    missing = sorted(set(items) - used)
    if not missing:
        return parsed
    repaired = deepcopy(parsed)
    output = repaired["events"]
    fixed: list[int] = []
    for index in missing:
        item = items[index]
        token = re.sub(r"[，。！？、,.!?\s]+", "", str(item.get("text", "")))
        if token not in {"好", "好的", "嗯", "啊", "对", "是"}:
            continue
        start, end = float(item["start"]), float(item["end"])
        for position, row in enumerate(output):
            row_start, row_end = float(row["start"]), float(row["end"])
            next_start = float(output[position + 1]["start"]) if position + 1 < len(output) else float("inf")
            if row_start - 0.01 <= start and row_end <= start + 0.05 and end <= next_start + 0.01:
                row["item_indices"] = sorted([*(int(value) for value in row["item_indices"]), index])
                row["end"] = max(row_end, end)
                fixed.append(index)
                break
            if row_start - 0.01 <= start and end <= row_end + 0.01:
                row["item_indices"] = sorted([*(int(value) for value in row["item_indices"]), index])
                fixed.append(index)
                break
    if fixed:
        repaired["_auto_repaired_item_indices"] = fixed
    return repaired


def repair_local_alignment_defects(parsed: dict[str, Any], draft: dict[str, Any]) -> dict[str, Any]:
    """Repair unambiguous duplicate IDs and small timestamp mismatches.

    Event grouping/type stays exactly as returned by the model. Only transcript
    timestamps are used for time corrections, and every correction is audited.
    """
    rows = parsed.get("events")
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        return parsed
    items = {item["index"]: item for event in draft.get("events", [])
             for item in event.get("transcript_items", [])}
    result = deepcopy(parsed)
    output = result["events"]
    duplicate_repairs: list[int] = []
    occurrences: dict[int, list[int]] = {}
    try:
        for event_index, row in enumerate(output):
            for value in row.get("item_indices", []):
                occurrences.setdefault(int(value), []).append(event_index)
        for item_id, event_indices in occurrences.items():
            if len(event_indices) < 2 or item_id not in items:
                continue
            item = items[item_id]
            item_start, item_end = float(item["start"]), float(item["end"])
            duration = item_end - item_start
            if duration <= 0:
                continue
            covering = []
            for event_index in event_indices:
                row = output[event_index]
                overlap = max(0.0, min(float(row["end"]), item_end) - max(float(row["start"]), item_start))
                if overlap >= duration * 0.95:
                    covering.append(event_index)
            if len(covering) != 1:
                continue
            owner = covering[0]
            if any(len(output[index]["item_indices"]) <= 1 for index in event_indices if index != owner):
                continue
            for event_index in event_indices:
                if event_index != owner:
                    output[event_index]["item_indices"] = [
                        value for value in output[event_index]["item_indices"] if int(value) != item_id
                    ]
            duplicate_repairs.append(item_id)
    except (KeyError, TypeError, ValueError):
        return parsed

    boundary_repairs: list[dict[str, Any]] = []
    previous_end = -1.0
    for event_index, row in enumerate(output):
        try:
            ids = [int(value) for value in row["item_indices"]]
            if not ids or any(value not in items for value in ids):
                return parsed
            lower = min(float(items[value]["start"]) for value in ids)
            upper = max(float(items[value]["end"]) for value in ids)
            old_start, old_end = float(row["start"]), float(row["end"])
        except (KeyError, TypeError, ValueError):
            return parsed
        if (old_start < lower - 0.01 or old_end > upper + 0.01
                or old_end < upper - 0.01 or old_start < previous_end):
            # Start shifts over 20s or end shifts over 60s need manual review.
            # End corrections can be larger because the model sometimes ends
            # an event before the last transcript item it explicitly assigned.
            if abs(old_start - lower) > 20.0 or abs(old_end - upper) > 60.0:
                return parsed
            new_start = max(lower, previous_end)
            if new_start > lower + 2.0 or upper <= new_start:
                return parsed
            row["start"], row["end"] = round(new_start, 3), round(upper, 3)
            boundary_repairs.append({"event_index": event_index,
                                     "start_from": old_start, "start_to": row["start"],
                                     "end_from": old_end, "end_to": row["end"]})
        previous_end = float(row["end"])
    if duplicate_repairs:
        result["_auto_repaired_duplicate_indices"] = sorted(duplicate_repairs)
    if boundary_repairs:
        result["_auto_repaired_boundaries"] = boundary_repairs
    return result


def validate_and_materialize(parsed: dict[str, Any], draft: dict[str, Any]) -> dict[str, Any]:
    rows = parsed.get("events")
    unit_rows = parsed.get("teaching_units")
    items = {
        item["index"]: item
        for event in draft.get("events", [])
        for item in event.get("transcript_items", [])
    }
    if not isinstance(rows, list) or not rows:
        raise ValueError("model result has no events")
    used: set[int] = set()
    output: list[dict[str, Any]] = []
    previous_end = -1.0
    for index, row in enumerate(rows):
        event_type = row.get("event_type")
        if event_type not in EVENT_TYPES:
            raise ValueError(f"invalid event_type: {event_type}")
        ids = [int(item) for item in row.get("item_indices", [])]
        if not ids:
            raise ValueError("item_indices must not be empty")
        if any(item not in items for item in ids):
            raise ValueError(f"unknown transcript item in event {index}: {ids}")
        if used.intersection(ids):
            raise ValueError(f"transcript item reused in event {index}: {ids}")
        used.update(ids)
        start = float(row["start"])
        end = float(row["end"])
        lower = min(items[item]["start"] for item in ids)
        upper = max(items[item]["end"] for item in ids)
        if start < lower - 0.01 or end > upper + 0.01 or end <= start or start < previous_end:
            raise ValueError(f"invalid event boundary: {start}-{end}")
        transcript_items = [items[item] for item in sorted(ids)]
        output.append({
            "event_id": f"event_{index:03d}",
            "event_type": event_type,
            "title": str(row.get("title", "")),
            "unit_id": str(row.get("unit_id", "")),
            "unit_title": str(row.get("unit_title", "")),
            "unit_type": str(row.get("unit_type", "other")),
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
            "transcript": "".join(item["text"] for item in transcript_items),
            "transcript_items": transcript_items,
            "phases": row.get("phases", []),
            "notes": str(row.get("notes", "")),
            "method": "text_llm_semantic_merge",
        })
        previous_end = end
    if used != set(items):
        missing = sorted(set(items) - used)
        raise ValueError(f"transcript items not assigned: {missing}")
    if any(not event["unit_id"] for event in output):
        if not isinstance(unit_rows, list) or not unit_rows:
            raise ValueError("each event must have unit_id or model must return teaching_units")
        event_to_unit: dict[int, dict[str, Any]] = {}
        for unit_index, unit in enumerate(unit_rows):
            event_indices = unit.get("event_indices", [])
            if not isinstance(event_indices, list) or not event_indices:
                raise ValueError(f"teaching unit {unit_index} has no event_indices")
            unit_id = str(unit.get("unit_id", f"unit_{unit_index + 1:03d}"))
            for event_index in event_indices:
                event_index = int(event_index)
                if event_index in event_to_unit or event_index < 0 or event_index >= len(output):
                    raise ValueError(f"invalid or reused event index in teaching unit {unit_index}")
                event_to_unit[event_index] = {
                    "unit_id": unit_id,
                    "unit_title": str(unit.get("title", "")),
                    "unit_type": str(unit.get("unit_type", "other")),
                }
        if set(event_to_unit) != set(range(len(output))):
            raise ValueError("teaching units do not cover every event")
        for event_index, event in enumerate(output):
            event.update(event_to_unit[event_index])
    teaching_units: list[dict[str, Any]] = []
    current_id = None
    for event in output:
        if event["unit_id"] != current_id:
            current_id = event["unit_id"]
            teaching_units.append({
                "unit_id": current_id,
                "title": event["unit_title"],
                "unit_type": event["unit_type"],
                "start": event["start"],
                "end": event["end"],
                "duration": 0.0,
                "event_ids": [],
                "notes": "",
            })
        unit = teaching_units[-1]
        unit["end"] = event["end"]
        unit["duration"] = round(unit["end"] - unit["start"], 3)
        unit["event_ids"].append(event["event_id"])
    if len({event["unit_id"] for event in output}) != len(teaching_units):
        raise ValueError("unit_id must be contiguous in time")
    for event in output:
        event["unit_id"] = next(
            unit["unit_id"] for unit in teaching_units if event["event_id"] in unit["event_ids"]
        )
    return {
        "metadata": {
            "method": "text_llm_semantic_merge",
            "event_count": len(output),
            "teaching_unit_count": len(teaching_units),
            "multimodal_called": False,
            "transcript_item_count": len(items),
            "auto_repaired_item_indices": parsed.get("_auto_repaired_item_indices", []),
            "auto_repaired_duplicate_indices": parsed.get("_auto_repaired_duplicate_indices", []),
            "auto_repaired_boundaries": parsed.get("_auto_repaired_boundaries", []),
        },
        "teaching_units": teaching_units,
        "events": output,
    }
