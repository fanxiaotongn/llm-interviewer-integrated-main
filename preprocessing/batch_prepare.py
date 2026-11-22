"""Resume-safe batch preprocessing without running scoring agents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from preprocessing.validate_dataset import audit_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _complete(root: Path, candidate_id: str, *, require_audio: bool) -> bool:
    processed = root / candidate_id / "processed"
    facts_file = processed / "facts.json"
    quality_file = processed / "event_quality_report.json"
    if not facts_file.is_file() or not quality_file.is_file():
        return False
    try:
        facts = json.loads(facts_file.read_text(encoding="utf-8"))
        quality = json.loads(quality_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if quality.get("status") != "passed" or facts.get("events", {}).get("status") != "formal":
        return False
    units = facts.get("teaching_units", {}).get("items", [])
    if not units or not all(
        any((root / candidate_id / frame.get("path", "")).is_file()
            for frame in unit.get("assets", {}).get("frames", []) if isinstance(frame, dict))
        for unit in units
    ):
        return False
    return not require_audio or facts.get("measurements", {}).get("audio", {}).get("status") == "waveform_derived"


def _write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = {
        "candidate_count": len(rows),
        "completed": sum(row["status"] == "completed" for row in rows),
        "skipped_existing": sum(row["status"] == "skipped_existing" for row in rows),
        "failed": sum(row["status"] == "failed" for row in rows),
        "candidates": rows,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="preprocess a validated batch; raw data is read-only")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--candidate-id", action="append", help="repeatable; default is every Agent7-ready candidate")
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be greater than zero")
    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()
    if output_root == data_root or data_root in output_root.parents:
        parser.error("output-root must not be inside the source dataset")
    audit = audit_dataset(data_root)
    ready = {row["candidate_id"] for row in audit["candidates"] if row.get("agent7_ready")}
    if args.candidate_id:
        unknown = set(args.candidate_id) - ready
        if unknown:
            parser.error(f"candidate(s) not ready for Agent7: {', '.join(sorted(unknown))}")
        selected = list(dict.fromkeys(args.candidate_id))
    else:
        selected = sorted(ready)
    if args.limit:
        selected = selected[:args.limit]
    if args.dry_run:
        print(json.dumps({"data_root": str(data_root), "output_root": str(output_root),
                          "candidate_count": len(selected), "candidate_ids": selected}, ensure_ascii=False))
        return 0
    output_root.mkdir(parents=True, exist_ok=True)
    logs = output_root / "batch_logs"
    logs.mkdir(exist_ok=True)
    rows: list[dict[str, Any]] = []
    summary_file = output_root / "batch_status.json"
    for index, candidate_id in enumerate(selected, start=1):
        if _complete(output_root, candidate_id, require_audio=not args.skip_audio):
            rows.append({"candidate_id": candidate_id, "status": "skipped_existing"})
            print(f"[{index}/{len(selected)}] {candidate_id}: already complete", flush=True)
            _write_summary(summary_file, rows)
            continue
        audio_only = not args.skip_audio and _complete(output_root, candidate_id, require_audio=False)
        if audio_only:
            command = [sys.executable, "-B", "-m", "preprocessing.commands", "audio",
                       "--candidate-id", candidate_id, "--data-root", str(data_root),
                       "--output-root", str(output_root)]
        else:
            command = [sys.executable, "-B", str(PROJECT_ROOT / "run_pipeline.py"),
                       "--candidate-id", candidate_id, "--data-root", str(data_root),
                       "--output-root", str(output_root), "--env", str(args.env.resolve()),
                       "--skip-evaluation"]
            if (output_root / candidate_id / "processed" / "_work" / "semantic_segmentation_raw.txt").is_file():
                command.append("--reuse-semantic-raw")
            if args.skip_audio:
                command.append("--skip-audio")
        log_file = logs / f"{candidate_id}{'.audio' if audio_only else ''}.log"
        print(f"[{index}/{len(selected)}] {candidate_id}: {'audio only' if audio_only else 'preparing'}", flush=True)
        with log_file.open("w", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False)
        status = "completed" if result.returncode == 0 and _complete(
            output_root, candidate_id, require_audio=not args.skip_audio,
        ) else "failed"
        rows.append({"candidate_id": candidate_id, "status": status,
                     "step": "audio_only" if audio_only else "full_preprocessing",
                     "log": str(log_file.resolve())})
        print(f"[{index}/{len(selected)}] {candidate_id}: {status}", flush=True)
        _write_summary(summary_file, rows)
    print(f"batch summary: {summary_file}")
    return 1 if any(row["status"] == "failed" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
