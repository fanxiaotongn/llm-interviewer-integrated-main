from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from agents.agent9_chief import (
    _question_material,
    _redact_examiner_page,
    _transcript_for_stage,
    evaluate,
)
from scoring.report_builder import build_report
from workflow.runner import run_candidate_workflow
from workflow.graph import _evaluation_node
import run_evaluation


class Agent9ChiefTests(unittest.TestCase):
    def test_question_material_uses_only_whitelisted_task_fields(self) -> None:
        material = _question_material({
            "question": {
                "title": "题目",
                "text": "正文",
                "requirements": ["要求"],
                "reference_scores": {"total": 100},
            },
            "scores": [{"examiner_score": 99}],
            "candidate_id": "sensitive-id",
        })
        self.assertEqual(material, {
            "title": "题目", "text": "正文", "requirements": ["要求"],
        })
        self.assertNotIn("scores", material)
        self.assertNotIn("candidate_id", material)

    def test_transcript_is_filtered_by_stage_and_keeps_absolute_timestamps(self) -> None:
        facts = {"transcript": {"items": [
            {"start": 10, "end": 12, "stage": "structured_qa", "text": "问答"},
            {"start": 12, "end": 13, "stage": "teaching", "text": "试讲"},
            {"start": 14, "end": 15, "stage": "defense", "text": "答辩"},
        ]}}
        rows = _transcript_for_stage(facts, "teaching_demo", 11, 13)
        self.assertEqual([row["text"] for row in rows], ["试讲"])
        self.assertEqual(rows[0]["start"], 12)

    def test_examiner_marking_is_removed_from_page_image(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "page.png"
            with Image.new("RGB", (100, 200), "black") as image:
                image.save(source)
            redacted = _redact_examiner_page(source, root / "work", 4)
            with Image.open(redacted) as image:
                self.assertEqual(image.getpixel((50, 190)), (255, 255, 255))
                self.assertEqual(image.getpixel((50, 100)), (0, 0, 0))

    def test_chief_report_is_separate_from_dimension_total(self) -> None:
        report = build_report("candidate", {
            "chief_examiner": {
                "status": "completed",
                "model": "test-model",
                "overall_review": {"overall_assessment": "整体观察"},
                "stage_reviews": [],
                "input_coverage": {"stages_reviewed": 3},
                "material_limitations": [],
                "usage": {"calls": 1},
            },
        })
        self.assertEqual(report["status"], "chief_assessed")
        self.assertEqual(report["chief_examiner"]["status"], "completed")
        self.assertEqual(report["chief_examiner"]["overall_review"]["overall_assessment"], "整体观察")
        self.assertIsNone(report["summary"]["total_score"])
        self.assertEqual(report["runtime"]["usage"]["agent9"]["calls"], 1)

    def test_incomplete_chief_sets_top_level_report_incomplete(self) -> None:
        report = build_report("candidate", {"chief_examiner": {
            "status": "incomplete", "overall_review": None, "stage_reviews": [],
            "input_coverage": {"stage_failures": ["video missing"]},
            "material_limitations": ["video missing"],
        }})
        self.assertEqual(report["status"], "incomplete")

    def test_evaluation_node_records_model_failures_without_aborting_workflow(self) -> None:
        with patch("agents.agent8_evaluation.evaluate", side_effect=RuntimeError("service unavailable")):
            result = _evaluation_node({
                "facts": {}, "options": {"score_teaching": True, "enabled_agents": ["teaching_evaluation"]},
            })
        output = result["agent_outputs"]["teaching_evaluation"]
        self.assertEqual(output["status"], "error")
        self.assertIsNone(output["score_details"]["score"])
        self.assertIn("service unavailable", output["score_details"]["reason"])

    def test_report_exposes_agent_error_reason(self) -> None:
        report = build_report("candidate", {"teaching_implementation": {
            "status": "error",
            "score_details": {"status": "error", "score": None, "reason": "Missing dependency: chromadb"},
            "evidence": {},
        }})
        agent7 = report["agents"]["agent7"]
        self.assertIn("Missing dependency: chromadb", agent7["assessment"]["summary"])
        self.assertIn("Missing dependency: chromadb", agent7["warnings"])

    def test_run_evaluation_refuses_to_overwrite_existing_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate_root = root / "data" / "candidate"
            candidate_root.mkdir(parents=True)
            existing = root / "outputs" / "candidate" / "agent_outputs" / "evaluation.json"
            existing.parent.mkdir(parents=True)
            existing.write_text("{}", encoding="utf-8")
            arguments = ["run_evaluation.py", "--candidate-id", "candidate",
                         "--data-root", str(root / "data"), "--output-root", str(root / "outputs")]
            with patch.object(sys, "argv", arguments), patch.object(
                run_evaluation.CandidateFileRepository, "load_candidate",
                return_value=SimpleNamespace(root=candidate_root),
            ):
                with self.assertRaisesRegex(FileExistsError, "避免覆盖既有结果"):
                    run_evaluation.main()

    def test_evaluate_reviews_all_stages_without_passing_reference_scores(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "candidate"
            output = Path(temporary) / "output"
            (root / "media").mkdir(parents=True)
            (root / "lesson_plan").mkdir()
            for name in ("qa.mp4", "teaching.mp4", "defense.mp4"):
                (root / "media" / name).write_bytes(b"video")
            Image.new("RGB", (100, 200), "black").save(root / "lesson_plan" / "page3.png")
            Image.new("RGB", (100, 200), "black").save(root / "lesson_plan" / "page4.png")
            manifest = {
                "question": {
                    "subject": "历史", "title": "题目", "text": "题目正文",
                    "requirements": ["完成试讲"],
                },
                "scores": [{"examiner_score": 99}],
                "media": {"stages": [
                    {"stage_id": "qa", "stage_name": "structured_qa", "video": {"path": "media/qa.mp4"}},
                    {"stage_id": "teaching", "stage_name": "teaching_demo", "video": {"path": "media/teaching.mp4"}},
                    {"stage_id": "defense", "stage_name": "defense_qa", "video": {"path": "media/defense.mp4"}},
                ]},
                "lesson_plan": {"pages": [
                    {"page": 3, "path": "lesson_plan/page3.png"},
                    {"page": 4, "path": "lesson_plan/page4.png"},
                ]},
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            facts = {
                "_asset_root": str(output),
                "stages": {"items": {
                    "structured_qa": {"start": 0, "end": 10},
                    "teaching": {"start": 10, "end": 20},
                    "defense": {"start": 20, "end": 30},
                }},
                "transcript": {"items": [
                    {"start": 1, "end": 2, "stage": "structured_qa", "text": "问答"},
                    {"start": 11, "end": 12, "stage": "teaching", "text": "试讲"},
                    {"start": 21, "end": 22, "stage": "defense", "text": "答辩"},
                ]},
                "lesson_plan": {"pages": [
                    {"page": 4, "ocr_text": "等第：优 主考官"},
                ]},
                "candidate": {"reference_scores": {"total": 99}},
            }
            model_results = [
                ({"stage": "observed", "evidence": []}, {"total_tokens": 10}),
                ({"stage": "observed", "evidence": []}, {"total_tokens": 10}),
                ({"stage": "observed", "evidence": []}, {"total_tokens": 10}),
                ({"overall_assessment": "整体评价", "evidence": []}, {"total_tokens": 10}),
            ]
            with patch("agents.agent9_chief._compress_video", side_effect=lambda path, *_: (path, "sampled")), \
                 patch("agents.agent9_chief.file_as_data_url", side_effect=lambda path: f"data:{Path(path).name}"), \
                 patch("agents.agent9_chief.call_json", side_effect=model_results) as model_call:
                result, _ = evaluate(facts, root)

            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["input_coverage"]["stages_reviewed"], 3)
            self.assertTrue(result["input_coverage"]["examiner_grade_excluded"])
            self.assertEqual(model_call.call_count, 4)
            all_prompts = " ".join(str(call.args[1]) for call in model_call.call_args_list)
            self.assertIn("题目正文", all_prompts)
            self.assertNotIn("99", all_prompts)

    def test_legacy_chief_flag_without_scoring_does_not_run_old_examiner(self) -> None:
        with patch("agents.agent9_chief.evaluate") as old_examiner:
            report = run_candidate_workflow(
                "candidate", {}, Path(".env"),
                score_teaching=False, score_multimodal=False, evaluate_chief=True,
            )
        old_examiner.assert_not_called()
        self.assertIsNone(report["summary"]["total_score"])


if __name__ == "__main__":
    unittest.main()
