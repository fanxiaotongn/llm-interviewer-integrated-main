"""Apply a targeted review using the existing score aggregation rules."""

from __future__ import annotations

import copy
import math
from typing import Any

from config.rubrics.loader import load_rubric, load_text_calibration
from scoring.agent_scorer import load_scoring_rubric


def review_rubric(module: str) -> dict[str, Any]:
    if module == "teaching_implementation":
        from agents.agent7_seven.engine import RULES

        return RULES
    if module in {"appearance", "verbal"}:
        return load_scoring_rubric(module)
    dimension = "thinking_quality" if module == "thinking" else module
    rubric = load_rubric(dimension)
    if module in {"professional_identity", "psychological_quality", "thinking"}:
        calibration = load_text_calibration()
        rubric["calibration"] = calibration["dimensions"][dimension]
        if dimension != "thinking_quality":
            rubric["mid_band_guide"] = calibration["mid_band_guide"]
    return rubric


def valid_score(score: Any, maximum: float) -> bool:
    return type(score) in (float, int) and math.isfinite(score) and 0 <= score <= maximum


def revise_score(
    module: str, current: dict[str, Any], changes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Recalculate the dimension with its original weights and section caps."""
    result = copy.deepcopy(current)
    if not changes:
        return result
    rows = {item["id"]: item for item in result["criteria"]}
    rubric = review_rubric(module)
    specs = rubric.get("criteria") or rubric.get("dimensions") or (
        rubric.get("scoring", {}).get("elements") or rubric.get("scoring", {}).get("dimensions") or []
    )
    specs_by_id = {spec["id"]: spec for spec in specs if isinstance(spec, dict)}
    seen = set()
    for change in changes:
        if not isinstance(change, dict):
            raise ValueError("复评分项格式无效")
        key = change.get("criterion_id")
        row = rows.get(key)
        reason = change.get("reason")
        if (row is None or key in seen or not isinstance(reason, str) or not reason.strip()
                or not isinstance(row.get("max_score"), (int, float))
                or not valid_score(change.get("score"), row["max_score"])):
            raise ValueError(f"复评分项、理由或分数无效：{key}")
        seen.add(key)
        score = change["score"]
        spec = specs_by_id.get(key, {})
        bands = spec.get("bands") or spec.get("performance_levels") or spec.get("levels") or []
        if isinstance(bands, dict):
            bands = [{"level": label, "range": limits} for label, limits in bands.items()]
        ranges = [(band, band.get("range") or band.get("score_range")) for band in bands]
        ranges = [(band, span) for band, span in ranges if isinstance(span, list) and len(span) == 2]
        selected = next(((band, span) for band, span in ranges if span[0] <= score <= span[1]), None)
        if ranges and selected is None:
            raise ValueError(f"复评分数不在量表档位内：{key}")
        row.update(score=score, reason=reason.strip(), level=None, score_range=None)
        if selected:
            band, span = selected
            row.update(level=band.get("id") or band.get("level") or band.get("band") or band.get("band_id"), score_range=span)
    if not rows or any(
        not isinstance(row.get("max_score"), (int, float))
        or not valid_score(row.get("score"), row["max_score"])
        for row in rows.values()
    ):
        raise ValueError("无法用有效分项合成复评分")
    if result["score"]["method"] == "section_caps":
        for boundary in result["boundaries"]:
            key = boundary["criterion"]
            ceiling = boundary.get("ceiling", boundary.get("after"))
            if isinstance(ceiling, (int, float)):
                ceiling += boundary.get("defense_recovery_after_classroom_boundary", 0)
            if key in seen and isinstance(ceiling, (int, float)) and rows[key]["score"] > ceiling:
                raise ValueError(f"复评分数超过教学实施边界：{key}")
        for section in result["sections"]:
            raw = round(sum(rows[key]["score"] for key in section["criteria"]), 1)
            caps = result["content_caps"] if section["id"] == "content" else []
            section.update(before_section_caps=raw, score=min([raw] + [cap["max_score"] for cap in caps]))
        score = round(sum(section["score"] for section in result["sections"]), 1)
    elif result["score"]["method"] == "weighted_average":
        weights = result["score"]["weights"]
        weighted = [(row["score"], weights.get(row["name"], 1.0)) for row in rows.values()]
        score = round(sum(value * weight for value, weight in weighted) / sum(weight for _, weight in weighted), 2)
    else:
        score = round(sum(row["score"] for row in rows.values()), 2)
    if not valid_score(score, result["score"]["max"]):
        raise ValueError("复评维度总分超出满分")
    result["score"].update(value=score, level=None)
    return result
