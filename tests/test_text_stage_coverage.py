"""文本评分输入的三阶段覆盖回归测试，不调用模型。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agents.context import build_text_dimension_context, validate_text_stage_coverage
from preprocessing.prepare_dataset import build_interview_transcript
from workflow.graph import EvaluationWorkflow
from workflow.state import CandidateRecord


class TextStageCoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        transcripts = root / "transcripts"
        transcripts.mkdir()
        (transcripts / "transcript.xfyun.json").write_text(
            json.dumps([
                {"start": 0, "end": 1, "text": "场外内容", "speaker": "0"},
                {"start": 10, "end": 12, "text": "结构化回答", "speaker": "1"},
                {"start": 19, "end": 21, "text": "跨边界回答", "speaker": "1"},
                {"start": 30, "end": 32, "text": "试讲内容", "speaker": "1"},
                {"start": 45, "end": 47, "text": "答辩回答", "speaker": "1"},
                {"start": 51, "end": 52, "text": "面试后内容", "speaker": "0"},
            ], ensure_ascii=False),
            encoding="utf-8",
        )
        self.candidate = CandidateRecord(candidate_id="sample", root=root)
        self.stages = {"items": {
            "structured_qa": {"start": 10, "end": 20},
            "teaching": {"start": 20, "end": 40},
            "defense": {"start": 40, "end": 50},
        }}

    def test_all_stages_reach_text_agents_without_duplicate_segments(self) -> None:
        items = build_interview_transcript(self.candidate, self.stages)
        self.assertEqual([item["stage"] for item in items], [
            "structured_qa", "structured_qa", "teaching", "defense",
        ])
        self.assertEqual(len({item["index"] for item in items}), len(items))
        self.assertEqual(items[1]["end"], 20)
        facts = {"stages": self.stages, "transcript": {"items": items}}
        self.assertEqual(validate_text_stage_coverage(facts), {
            "structured_qa": 2, "teaching": 1, "defense": 1,
        })
        by_stage = build_text_dimension_context(facts)["by_stage"]
        self.assertEqual(by_stage["structured_qa"][0]["text"], "结构化回答")
        self.assertEqual(by_stage["teaching"][0]["text"], "试讲内容")
        self.assertEqual(by_stage["defense"][0]["text"], "答辩回答")

    def test_old_teaching_only_facts_fail_before_workflow_starts(self) -> None:
        items = build_interview_transcript(self.candidate, self.stages)
        facts = {"stages": self.stages, "transcript": {
            "items": [item for item in items if item["stage"] == "teaching"],
        }}
        with self.assertRaisesRegex(ValueError, "structured_qa, defense"):
            validate_text_stage_coverage(facts)
        coroutine = EvaluationWorkflow.run_candidate(
            None, "sample", facts, None, score_text_dimensions=True,
        )
        try:
            with self.assertRaisesRegex(ValueError, "请检查原始转写"):
                coroutine.send(None)
        finally:
            coroutine.close()

    def test_missing_stage_boundary_cannot_silently_pass(self) -> None:
        facts = {"stages": {"items": {
            "teaching": self.stages["items"]["teaching"],
        }}, "transcript": {"items": [{
            "start": 30, "end": 32, "text": "试讲内容", "stage": "teaching",
        }]}}
        with self.assertRaisesRegex(ValueError, "缺少面试阶段边界：structured_qa, defense"):
            validate_text_stage_coverage(facts)


if __name__ == "__main__":
    unittest.main()
