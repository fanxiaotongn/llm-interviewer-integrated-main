"""数据集只读清点和预处理产物校验入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from preprocessing.prepare_dataset import validate_dataset, validate_unit_assets

__all__ = ["audit_dataset", "validate_dataset", "validate_unit_assets"]


EXPECTED_STAGES = ("structured_qa", "teaching_demo", "defense_qa")
EXPECTED_SCORE_ITEMS = {
    "职业认知", "心理素质", "仪表仪态", "言语表达", "思维品质", "教学设计", "教学实施", "教学评价",
}
EXPECTED_TEACHING_SECONDS = 600.0
SHORT_TEACHING_RATIO = 0.70


def assess_stage_completeness(candidate_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Separate missing source footage from a completed but short teaching demo."""
    stages = {stage.get("stage_name"): stage for stage in (manifest.get("media") or {}).get("stages") or []
              if isinstance(stage, dict)}
    durations: dict[str, float | None] = {}
    for name in EXPECTED_STAGES:
        video = (stages.get(name) or {}).get("video") or {}
        start, end = video.get("start_sec_in_full"), video.get("end_sec_in_full")
        durations[name] = round(float(end) - float(start), 2) if isinstance(start, (int, float)) and isinstance(end, (int, float)) else None
    defense = stages.get("defense_qa") or {}
    transcript_path = (defense.get("transcript") or {}).get("path")
    transcript = (candidate_root / transcript_path) if isinstance(transcript_path, str) and transcript_path else None
    try:
        defense_text_present = bool(transcript and transcript.is_file() and transcript.read_text(encoding="utf-8-sig").strip())
    except (OSError, UnicodeError):
        defense_text_present = False
    defense_duration = durations["defense_qa"]
    teaching_duration = durations["teaching_demo"]
    reasons = []
    if defense_duration is not None and defense_duration < 3 and not defense_text_present:
        reasons.append("考后答辩片段不足3秒且转录为空，三阶段原始资料不完整")
    status = "incomplete" if reasons else "review" if not defense_text_present else "complete"
    short_complete = status == "complete" and teaching_duration is not None and 0 < teaching_duration < EXPECTED_TEACHING_SECONDS * SHORT_TEACHING_RATIO
    return {"status": status, "reasons": reasons, "stage_durations": durations,
            "short_complete_teaching": short_complete, "expected_teaching_seconds": EXPECTED_TEACHING_SECONDS}


def _check_file(root: Path, value: Any, label: str, issues: list[str], *, text: bool = False) -> None:
    if not isinstance(value, str) or not value.strip():
        issues.append(f"{label}: 路径缺失")
        return
    path = Path(value)
    path = path if path.is_absolute() else root / path
    if not path.is_file() or path.stat().st_size == 0:
        issues.append(f"{label}: 文件不存在或为空 ({value})")
        return
    if text:
        try:
            if not path.read_text(encoding="utf-8-sig").strip():
                issues.append(f"{label}: 文本为空 ({value})")
        except UnicodeError:
            issues.append(f"{label}: 文本不是 UTF-8 ({value})")


def audit_dataset(data_root: Path) -> dict[str, Any]:
    """Check all candidate manifests without touching the source dataset."""
    root = data_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"数据集目录不存在: {root}")
    rows = []
    for candidate_root in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.name):
        issues: list[str] = []
        warnings: list[str] = []
        manifest_path = candidate_root / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            if not isinstance(manifest, dict):
                raise ValueError("顶层不是 JSON 对象")
        except (OSError, UnicodeError, ValueError) as error:
            rows.append({"candidate_id": candidate_root.name, "status": "invalid",
                         "issues": [f"manifest.json 无法读取: {error}"], "warnings": [],
                         "agent7_ready": False})
            continue
        if str(manifest.get("sample_id")) != candidate_root.name:
            issues.append("sample_id 与目录名不一致")
        question = manifest.get("question") or {}
        if not isinstance(question, dict) or not str(question.get("text") or "").strip():
            issues.append("考题文本缺失")
        media = manifest.get("media") or {}
        completeness = assess_stage_completeness(candidate_root, manifest)
        if completeness["status"] == "incomplete":
            issues.extend(completeness["reasons"])
        elif completeness["status"] == "review":
            warnings.append("考后答辩缺少可读转录，需复核三阶段完整性")
        full = media.get("full_video") or {}
        _check_file(candidate_root, full.get("path"), "完整视频", issues)
        transcript = full.get("transcript") or {}
        _check_file(candidate_root, transcript.get("path"), "原始转录 JSON", issues)
        _check_file(candidate_root, transcript.get("plain_text_path"), "完整转录文本", issues, text=True)
        stages = media.get("stages") or []
        names = tuple(stage.get("stage_name") for stage in stages if isinstance(stage, dict))
        if names != EXPECTED_STAGES:
            issues.append(f"三阶段顺序不符: {names}")
        for stage in stages:
            if not isinstance(stage, dict):
                issues.append("阶段信息不是对象")
                continue
            name = str(stage.get("stage_name") or "unknown")
            _check_file(candidate_root, (stage.get("video") or {}).get("path"), f"{name}视频", issues)
            transcript_path = (stage.get("transcript") or {}).get("path")
            if name == "defense_qa" and isinstance(transcript_path, str) and transcript_path:
                path = Path(transcript_path)
                path = path if path.is_absolute() else candidate_root / path
                if path.is_file() and path.stat().st_size == 0:
                    warnings.append("考后答辩转录为空；原视频可能没有该环节，完整八维评分须标注输入缺失")
                else:
                    _check_file(candidate_root, transcript_path, f"{name}转录", issues, text=True)
            else:
                _check_file(candidate_root, transcript_path, f"{name}转录", issues, text=True)
            video = stage.get("video") or {}
            start, end = video.get("start_sec_in_full"), video.get("end_sec_in_full")
            if not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or end <= start:
                issues.append(f"{name}时间范围无效")
        plan = manifest.get("lesson_plan") or {}
        pages = plan.get("pages") or []
        if not pages:
            issues.append("教案页缺失")
        for page in pages:
            _check_file(candidate_root, page.get("path") if isinstance(page, dict) else None,
                        "教案页面", issues)
        _check_file(candidate_root, "lesson_plan/handwriting.json", "教案转写", issues)
        scores = manifest.get("scores") or []
        score_items = {str(row.get("item")) for row in scores if isinstance(row, dict)}
        if len(scores) != 8 or score_items != EXPECTED_SCORE_ITEMS:
            issues.append("八项考官分缺失、重复或名称不符")
        teaching_score = None
        for score in scores:
            if not isinstance(score, dict):
                issues.append("考官分项不是对象")
                continue
            value = score.get("examiner_score")
            if not isinstance(value, (int, float)) or not 0 <= value <= 10:
                issues.append(f"{score.get('item')}考官分超出 0–10")
            if score.get("item") == "教学实施":
                teaching_score = value
                if score.get("weight") != 3.5:
                    issues.append("教学实施权重不是 3.5")
        if not isinstance(manifest.get("total_score"), (int, float)):
            issues.append("总分缺失")
        rows.append({"candidate_id": candidate_root.name,
                     "status": "invalid" if issues else "partial" if warnings else "ready",
                     "agent7_ready": not issues and completeness["status"] == "complete",
                     "input_completeness": completeness,
                     "teaching_examiner_score": teaching_score,
                     "issues": issues, "warnings": warnings})
    ready = sum(row["status"] == "ready" for row in rows)
    partial = sum(row["status"] == "partial" for row in rows)
    return {"data_root": str(root), "directory_count": len(rows), "ready_count": ready,
            "partial_count": partial, "agent7_ready_count": ready + partial,
            "invalid_count": len(rows) - ready - partial, "candidates": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="read-only audit of candidate manifests and referenced files")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = audit_dataset(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"directories={report['directory_count']} ready={report['ready_count']} "
          f"partial={report['partial_count']} agent7_ready={report['agent7_ready_count']} "
          f"invalid={report['invalid_count']} report={args.output.resolve()}")
    for row in report["candidates"]:
        notes = row["issues"] + row["warnings"]
        if notes:
            print(f"{row['candidate_id']}: {'; '.join(notes)}")
    return 0 if not report["invalid_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

