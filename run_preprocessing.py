from __future__ import annotations

import argparse
import json
from pathlib import Path

from preprocessing.prepare_dataset import (
    build_facts,
    build_semantic_segmentation_prompt,
    build_teaching_event_draft,
    load_event_assets,
    validate_dataset,
)
from preprocessing.repository import CandidateFileRepository
from preprocessing.prepare_dataset import build_teaching_timeline


def main() -> int:
    parser = argparse.ArgumentParser(description="validate and prepare the candidate dataset")
    parser.add_argument("--data-root", type=Path, default=Path("data/candidates"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--candidate-id", help="only process one candidate; omit to process all candidates")
    parser.add_argument("--skip-assets", action="store_true", help="only build draft events and evidence")
    parser.add_argument(
        "--with-psych-audio",
        action="store_true",
        help="also run the slow waveform-based psychological audio analysis",
    )
    args = parser.parse_args()

    repository = CandidateFileRepository(args.data_root)
    report = validate_dataset(repository)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "dataset_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    candidate_ids = repository.list_candidate_ids()
    if args.candidate_id:
        if args.candidate_id not in candidate_ids:
            raise FileNotFoundError(f"candidate not found: {args.candidate_id}")
        candidate_ids = [args.candidate_id]

    for candidate_id in candidate_ids:
        candidate = repository.load_candidate(candidate_id)
        out = args.output_root / candidate_id
        out.mkdir(parents=True, exist_ok=True)
        processed = out / "processed"
        processed.mkdir(parents=True, exist_ok=True)
        work = processed / "_work"
        work.mkdir(parents=True, exist_ok=True)
        
        (work / "teaching_timeline.json").write_text(
            json.dumps(build_teaching_timeline(candidate), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        draft = build_teaching_event_draft(candidate)
        (work / "teaching_events_draft.json").write_text(
            json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (work / "semantic_segmentation_prompt.json").write_text(
            json.dumps(build_semantic_segmentation_prompt(draft), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # 规则初稿只用于文本语义切分；正式媒体资产在教学组织单元确定后生成。
        (processed / "facts.json").write_text(
            json.dumps(
                build_facts(candidate, processed, include_psych_audio=args.with_psych_audio),
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    print(f"validated {report['candidate_count']} candidates; outputs: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
