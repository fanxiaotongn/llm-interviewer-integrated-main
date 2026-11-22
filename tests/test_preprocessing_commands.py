"""预处理独立入口的离线回归；不调用模型或修改真实考生数据。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from preprocessing import batch_prepare, commands


class PreprocessingCommandTests(unittest.TestCase):
    def test_semantic_dry_run_never_calls_model(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            work = Path(temporary) / "sample" / "processed" / "_work"
            work.mkdir(parents=True)
            (work / "semantic_segmentation_prompt.json").write_text("{}", encoding="utf-8")
            (work / "teaching_events_draft.json").write_text("{}", encoding="utf-8")
            with patch("preprocessing.semantic_segmentation.call_text_model") as model:
                result = commands.main(["semantic-segmentation", "--candidate-id", "sample", "--output-root", temporary, "--dry-run"])
            self.assertEqual(result, 0)
            model.assert_not_called()

    def test_quality_command_merges_report_into_facts(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            processed = Path(temporary) / "sample" / "processed"
            processed.mkdir(parents=True)
            facts_path = processed / "facts.json"
            facts_path.write_text('{"candidate": {"candidate_id": "sample"}}', encoding="utf-8")
            report = {"status": "passed", "event_count": 2, "issues": [], "warnings": []}
            with patch("preprocessing.repository.CandidateFileRepository.load_candidate", return_value=object()), \
                 patch("preprocessing.prepare_dataset.validate_unit_assets", return_value=report):
                result = commands.main(["event-quality", "--candidate-id", "sample", "--output-root", temporary])
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(facts_path.read_text(encoding="utf-8"))["quality"], report)
            self.assertEqual(json.loads((processed / "event_quality_report.json").read_text(encoding="utf-8")), report)

    def test_audio_command_preserves_facts_and_adds_measurements(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            processed = Path(temporary) / "sample" / "processed"
            processed.mkdir(parents=True)
            facts_path = processed / "facts.json"
            facts_path.write_text('{"candidate": {"candidate_id": "sample"}, "quality": {"status": "passed"}}', encoding="utf-8")
            summary = {"audio_available": True, "value": 1}
            with patch("preprocessing.repository.CandidateFileRepository.load_candidate", return_value=object()), \
                 patch("preprocessing.psych_audio.build_psych_audio_measurements", return_value=(summary, {})):
                result = commands.main(["audio", "--candidate-id", "sample", "--output-root", temporary])
            self.assertEqual(result, 0)
            facts = json.loads(facts_path.read_text(encoding="utf-8"))
            self.assertEqual(facts["quality"]["status"], "passed")
            self.assertEqual(facts["measurements"]["audio"]["status"], "waveform_derived")
            self.assertEqual(facts["measurements"]["psychological_assistive"], summary)

    def test_batch_audio_resume_does_not_repeat_semantic_segmentation(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            output = root / "output"
            audit = {"candidates": [{"candidate_id": "sample", "agent7_ready": True}]}
            with patch.object(batch_prepare, "audit_dataset", return_value=audit), \
                 patch.object(batch_prepare, "_complete", side_effect=[False, True, True]), \
                 patch.object(batch_prepare.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
                result = batch_prepare.main(["--data-root", str(source), "--output-root", str(output)])
            self.assertEqual(result, 0)
            command = run.call_args.args[0]
            self.assertIn("preprocessing.commands", command)
            self.assertIn("audio", command)
            self.assertNotIn("run_pipeline.py", " ".join(command))


if __name__ == "__main__":
    unittest.main()
