"""Agent7 input and scoring boundary checks; no model or network calls."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.agent7_legacy import _normalize_evidence
from preprocessing.validate_dataset import assess_stage_completeness
from scoring.agent_scorer import load_scoring_rubric, score_module


class Agent7CalibrationTests(unittest.TestCase):
    def setUp(self):
        from scoring.agent_scorer import RUBRIC_FILES
        patcher = patch.dict(RUBRIC_FILES, {"teaching_implementation": "agent7_implementation_legacy.json"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_missing_defense_is_excluded_but_completed_short_teaching_is_ready(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            root = Path(temporary)
            transcript = root / "defense.txt"
            transcript.write_text("考生请回答问题。", encoding="utf-8")
            stages = [
                {"stage_name": "structured_qa", "video": {"start_sec_in_full": 0, "end_sec_in_full": 180}},
                {"stage_name": "teaching_demo", "video": {"start_sec_in_full": 180, "end_sec_in_full": 507.29}},
                {"stage_name": "defense_qa", "video": {"start_sec_in_full": 507.29, "end_sec_in_full": 607.29},
                 "transcript": {"path": "defense.txt"}},
            ]
            manifest = {"media": {"stages": stages}}
            complete = assess_stage_completeness(root, manifest)
            self.assertEqual(complete["status"], "complete")
            self.assertTrue(complete["short_complete_teaching"])
            transcript.write_text("", encoding="utf-8")
            stages[2]["video"]["end_sec_in_full"] = 507.79
            incomplete = assess_stage_completeness(root, manifest)
            self.assertEqual(incomplete["status"], "incomplete")
            self.assertFalse(incomplete["short_complete_teaching"])

    def test_unobservable_real_students_are_not_negative_evidence(self) -> None:
        rows = [{"id": 9, "status": "部分支持", "missing_or_risk": [
            "无生试讲中无法核实真实学生思考过程", "教师没有追问"], "confidence": 0.8}]
        normalized = _normalize_evidence(rows, {9}, "text")
        self.assertEqual(normalized[0]["missing_or_risk"], ["教师没有追问"])

    @staticmethod
    def _scoring_case(board_score: float, organization_score: float) -> tuple[list[dict], dict]:
        rubric = load_scoring_rubric("teaching_implementation")
        scores = {"motivation": 4.0, "content": 6.5, "interaction": 2.5,
                  "board": board_score, "organization": organization_score}
        ids = {"motivation": 1, "content": 4, "interaction": 8, "board": 11, "organization": 13}
        evidence = [{"id": number, "status": "部分支持", "source": "text"} for number in (1, 4, 8, 13)]
        evidence.append({"id": 11, "status": "部分支持", "source": "board_visual", "content_level": "outline_only"})
        dimensions = []
        for criterion in rubric["dimensions"]:
            value = scores[criterion["id"]]
            band = next(row["score_range"] for row in criterion["levels"] if row["score_range"][0] <= value <= row["score_range"][1])
            dimensions.append({"id": criterion["id"], "score": value, "score_range": band,
                               "supporting_evidence_ids": [ids[criterion["id"]]],
                               "main_strength": "有现场证据", "main_problem": "有局部不足",
                               "why_not_lower_band": "核心功能尚成立", "why_not_higher_band": "表现不充分"})
        return evidence, {"dimensions": dimensions, "score": sum(scores.values())}

    def test_empty_board_outline_cannot_enter_middle_band(self) -> None:
        evidence, answer = self._scoring_case(5.0, 5.0)
        with patch("scoring.agent_scorer.call_json", return_value=(answer, {})):
            with self.assertRaisesRegex(ValueError, "板书可见内容"):
                score_module("teaching_implementation", evidence)

    def test_completed_early_teaching_cannot_enter_top_organization_band(self) -> None:
        evidence, answer = self._scoring_case(4.0, 6.0)
        with patch("scoring.agent_scorer.call_json", return_value=(answer, {})):
            with self.assertRaisesRegex(ValueError, "明显提前结束"):
                score_module("teaching_implementation", evidence, context={"time_use": {"clearly_early_end": True}})


if __name__ == "__main__":
    unittest.main()
