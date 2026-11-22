"""可独立运行的预处理阶段；完整链路由根目录 run_pipeline.py 编排。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _add_candidate_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=Path, default=Path("data/candidates"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--candidate-id", required=True)


def semantic_segmentation(args: argparse.Namespace) -> int:
    from preprocessing.prepare_dataset import build_facts, build_unit_assets
    from preprocessing.repository import CandidateFileRepository
    from preprocessing.semantic_segmentation import (
        call_text_model, parse_json, repair_local_alignment_defects,
        repair_missing_short_turns, validate_and_materialize,
    )

    processed = args.output_root / args.candidate_id / "processed"
    work = processed / "_work"
    prompt_file = work / "semantic_segmentation_prompt.json"
    draft_file = work / "teaching_events_draft.json"
    if not prompt_file.exists() or not draft_file.exists():
        raise FileNotFoundError("run run_preprocessing.py first")
    if args.dry_run:
        print(prompt_file)
        return 0

    draft = json.loads(draft_file.read_text(encoding="utf-8"))
    formal_file = work / "teaching_events.json"
    if args.assets_only:
        formal = json.loads(formal_file.read_text(encoding="utf-8"))
    else:
        raw_file = work / "semantic_segmentation_raw.txt"
        if args.reuse_raw:
            raw, usage = raw_file.read_text(encoding="utf-8"), {"reused_saved_response": True}
        else:
            raw, usage = call_text_model(prompt_file, args.env)
        work.mkdir(parents=True, exist_ok=True)
        if not args.reuse_raw:
            raw_file.write_text(raw, encoding="utf-8")
        parsed = repair_missing_short_turns(parse_json(raw), draft)
        try:
            formal = validate_and_materialize(parsed, draft)
        except ValueError as error:
            if not any(token in str(error) for token in ("transcript item reused", "invalid event boundary")):
                raise
            repaired = repair_local_alignment_defects(parsed, draft)
            if repaired is parsed:
                raise
            formal = validate_and_materialize(repaired, draft)
        formal["metadata"]["usage"] = usage
        formal["metadata"]["raw_output_path"] = str(raw_file.resolve())
        formal_file.write_text(json.dumps(formal, ensure_ascii=False, indent=2), encoding="utf-8")

    candidate = CandidateFileRepository(args.data_root).load_candidate(args.candidate_id)
    build_unit_assets(candidate, formal["teaching_units"], processed / "unit_assets")
    (processed / "facts.json").write_text(
        json.dumps(build_facts(candidate, processed), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"wrote {len(formal['events'])} formal teaching events and regenerated assets")
    return 0


def event_quality(args: argparse.Namespace) -> int:
    from preprocessing.prepare_dataset import validate_unit_assets
    from preprocessing.repository import CandidateFileRepository

    candidate = CandidateFileRepository(args.data_root).load_candidate(args.candidate_id)
    processed = args.output_root / args.candidate_id / "processed"
    work = processed / "_work"
    report = validate_unit_assets(
        candidate,
        work / "teaching_events.json",
        processed / "unit_assets" / "unit_cards.json",
    )
    output = processed / "event_quality_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    facts_path = processed / "facts.json"
    if facts_path.exists():
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
        facts["quality"] = report
        facts_path.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"status={report['status']}; events={report['event_count']}; output={output}")
    if report["issues"]:
        for issue in report["issues"]:
            print(f"ISSUE: {issue}")
        return 1
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    return 0


def audio(args: argparse.Namespace) -> int:
    from preprocessing.psych_audio import build_psych_audio_measurements
    from preprocessing.repository import CandidateFileRepository

    candidate = CandidateFileRepository(args.data_root).load_candidate(args.candidate_id)
    processed = args.output_root / args.candidate_id / "processed"
    facts_path = processed / "facts.json"
    if not facts_path.exists():
        raise FileNotFoundError(f"请先运行 run_preprocessing.py 生成 {facts_path}")

    summary, _report = build_psych_audio_measurements(
        candidate, processed / "psych_quality_report.json"
    )
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    measurements = facts.setdefault("measurements", {})
    measurements["audio"] = {
        "status": "waveform_derived" if summary.get("audio_available") else "unavailable",
        "scope": "whole_interview_and_stage_level",
        "psych_quality": summary,
    }
    measurements["psychological_assistive"] = summary
    facts_path.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"audio measurements updated: {facts_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="run a single preprocessing stage")
    stages = parser.add_subparsers(dest="stage", required=True)
    semantic = stages.add_parser("semantic-segmentation", help="DeepSeek text-only event segmentation")
    _add_candidate_paths(semantic)
    semantic.add_argument("--env", type=Path, default=Path(".env"))
    semantic.add_argument("--dry-run", action="store_true")
    semantic.add_argument("--assets-only", action="store_true", help="reuse formal events and rebuild media only")
    semantic.add_argument("--reuse-raw", action="store_true", help="validate a saved model response without another API call")
    quality = stages.add_parser("event-quality", help="validate teaching events and unit media")
    _add_candidate_paths(quality)
    sound = stages.add_parser("audio", help="calculate waveform metrics and merge into facts.json")
    _add_candidate_paths(sound)
    args = parser.parse_args(argv)
    return {"semantic-segmentation": semantic_segmentation, "event-quality": event_quality, "audio": audio}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
