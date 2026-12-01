import asyncio
import json
import unittest
from unittest.mock import patch

from agents.agent10_arbitration import arbitrate
from scoring.report_builder import build_report, empty_report
from workflow.graph import EvaluationWorkflow


class ArbitrationTests(unittest.TestCase):
    def test_invalid_participant_in_initial_arbitration_gets_one_bounded_repair(self):
        calls = []
        responses = [
            {"status": "needs_review", "summary": "待复核。", "human_review_required": True,
             "limitations": [], "conflicts": [{"id": "AR01", "issue": "冲突", "involved_agents": ["agent9"],
              "positions": [], "evidence_refs": [], "disposition": "recheck_required",
              "rationale": "需要复核。", "upstream_feedback": []}]},
            {"status": "needs_review", "summary": "白名单内待复核。", "human_review_required": True,
             "limitations": [], "conflicts": [{"id": "AR01", "issue": "冲突", "involved_agents": ["agent7"],
              "positions": [{"agent": "agent7", "conclusion": "待复核"}], "evidence_refs": [],
              "disposition": "recheck_required", "rationale": "需要复核。", "upstream_feedback": []}]},
        ]

        def model(*_):
            calls.append(1)
            return responses.pop(0), {}

        result, _ = arbitrate({"agent7": {"status": "scored"}}, model_call=model)

        self.assertEqual(len(calls), 2)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["conflicts"][0]["involved_agents"], ["teaching_implementation"])

    def test_clear_arbitration_preserves_source_outputs_and_question_context(self):
        captured = {}

        def model_call(system, user, env_file):
            captured["user"] = user
            return {
                "status": "clear", "summary": "各Agent结论一致。", "conflicts": [],
                "human_review_required": False, "limitations": [],
            }, {"total_tokens": 10}

        outputs = {"agent7": {"status": "scored", "score_details": {"score": 21.0}}}
        result, usage = arbitrate(
            outputs, {"question": {"title": "样题", "requirements": ["说明史实"]}},
            model_call=model_call,
        )
        submitted = json.loads(captured["user"])
        self.assertEqual(submitted["source_context"]["question"]["title"], "样题")
        self.assertEqual(submitted["agent_outputs"]["agent7"]["score_details"]["score"], 21.0)
        self.assertEqual(result["status"], "clear")
        self.assertEqual(result["reviewed_agents"], ["agent7"])
        self.assertEqual(result["score_policy"], "仲裁不直接修改评分；分数变更须由原评分Agent复核后重新提交。")
        self.assertEqual(usage["total_tokens"], 10)
        self.assertEqual(outputs["agent7"]["score_details"]["score"], 21.0)

    def test_conflict_returns_targeted_feedback_and_requires_review(self):
        response = {
            "status": "needs_review", "summary": "教材证据与史实结论仍需核对。",
            "conflicts": [{
                "id": "AR01", "category": "evidence", "issue": "教材依据是否直接冲突",
                "involved_agents": ["agent7", "redline_detection"],
                "positions": [
                    {"agent": "agent7", "conclusion": "已确认错误"},
                    {"agent": "redline_detection", "conclusion": "未筛查史实"},
                ],
                "evidence_refs": [{"agent": "agent7", "ref": "KB01", "quote": "教材依据"}],
                "disposition": "recheck_required", "rationale": "需要原文直接矛盾证据。",
                "upstream_feedback": [{
                    "target_agent": "agent7", "question": "请核对教材原句是否直接否定该说法。",
                    "evidence_to_review": ["KB01", "T0001"],
                }],
            }],
            "human_review_required": True, "limitations": [],
        }
        result, _ = arbitrate(
            {"agent7": {"status": "scored"}, "redline_detection": {"status": "clear"}},
            model_call=lambda *_: (response, {}),
        )
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["conflicts"][0]["score_changes"], [])
        self.assertEqual(result["upstream_feedback"][0]["target_agent"], "teaching_implementation")
        self.assertTrue(result["human_review_required"])

    def test_unknown_agent_in_feedback_fails_validation(self):
        response = {
            "status": "needs_review", "summary": "待复核。", "human_review_required": True,
            "limitations": [], "conflicts": [{
                "id": "AR01", "issue": "结论冲突", "involved_agents": ["agent7"],
                "positions": [], "evidence_refs": [], "disposition": "recheck_required",
                "rationale": "需要复核。", "upstream_feedback": [{
                    "target_agent": "agent99", "question": "请复核。", "evidence_to_review": [],
                }],
            }],
        }
        with self.assertRaisesRegex(ValueError, "上游定向复核请求无效"):
            arbitrate({"agent7": {"status": "scored"}}, model_call=lambda *_: (response, {}))

    def test_report_exposes_arbitration_and_empty_contract(self):
        empty = empty_report("candidate")
        self.assertEqual(empty["arbitration"]["status"], "pending")
        report = build_report("candidate", {"arbitration": {
            "status": "needs_review", "arbitration": {
                "status": "needs_review", "summary": "证据待复核。", "conflicts": [],
                "upstream_feedback": [], "human_review_required": True,
                "score_policy": "不改分", "limitations": [],
            }, "usage": {"total_tokens": 14},
        }})
        self.assertEqual(report["arbitration"]["status"], "needs_review")
        self.assertEqual(report["runtime"]["usage"]["agent10"]["total_tokens"], 14)

    def test_langgraph_arbitrates_after_agent7_and_finalized_redline(self):
        response = {
            "status": "clear", "summary": "当前输出一致。", "conflicts": [],
            "human_review_required": False, "limitations": [],
        }
        observed = {}

        def model_call(system, user, env_file):
            submitted = json.loads(user)
            observed.update(submitted["agent_outputs"])
            return response, {"calls": 1}

        implementation = {"agent_outputs": {"teaching_implementation": {
            "status": "scored", "score_details": {"stages": {"board": {
                "content_level": "discipline_labels", "observations": [
                    {"id": "BE01", "visible_text": "板书原文"},
                ],
            }}},
        }}}
        with patch("workflow.graph._speaker_role_node", return_value={}), \
             patch("workflow.graph._implementation_node", return_value=implementation), \
             patch("agents.redline_detection.scan_candidate_material", return_value=(
                 {"status": "clear", "findings": [], "limitations": [], "coverage": {}}, {"calls": 1}
             )), \
             patch("agents.redline_detection.scan_board_observations", return_value=(
                 {"status": "clear", "findings": [], "limitations": [], "coverage": {}}, {"calls": 1}
             )), \
             patch("agents.agent10_arbitration.call_json", side_effect=model_call) as call:
            raw = asyncio.run(EvaluationWorkflow().run_candidate(
                "candidate", {"question": {"title": "样题"}}, None,
                score_teaching=True,
                enabled_agents=["teaching_implementation", "redline_detection", "arbitration"],
            ))
        self.assertEqual(raw["modules"]["arbitration"]["status"], "clear")
        self.assertIn("teaching_implementation", observed)
        self.assertEqual(observed["redline_detection"]["risk_review"]["status"], "clear")
        self.assertEqual(raw["modules"]["arbitration"]["arbitration"]["reviewed_agents"], [
            "redline_detection", "teaching_implementation",
        ])
        self.assertEqual(call.call_count, 1)


if __name__ == "__main__":
    unittest.main()
