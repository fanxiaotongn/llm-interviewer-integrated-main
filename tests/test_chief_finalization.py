import unittest
from unittest.mock import patch

from agents.chief_examiner import _final_rulings, evaluate_chief


class ChiefFinalizationTests(unittest.TestCase):
    def setUp(self):
        self.issue = {
            "id": "AR01",
            "involved_agents": ["teaching_implementation"],
            "issue": "C1理由与证据存在表述冲突",
        }

    def test_retries_a_legal_needs_review_decision_without_score_adjustment(self):
        invalid = {"summary": "需复核", "human_review_required": True, "decisions": [
            {"issue_id": "AR01", "disposition": "invalid", "reason": "结构状态无效", "adjustments": []},
        ]}
        repaired = {"summary": "争议仍需人工复核", "human_review_required": True, "decisions": [
            {"issue_id": "AR01", "disposition": "needs_review", "reason": "证据仍有歧义",
             "adjustments": []},
        ]}
        with patch("agents.chief_examiner.call_json", side_effect=[(invalid, {}), (repaired, {})]) as model:
            summary, decisions, revised, human, usage = _final_rulings(
                [self.issue], {"teaching_implementation": {"status": "completed"}},
                {"teaching_implementation": {"score": {"value": 20}}}, {}, {},
                {"status": "needs_review"}, None,
            )

        self.assertEqual(model.call_count, 2)
        self.assertEqual(decisions[0]["disposition"], "needs_review")
        self.assertEqual(decisions[0]["adjustments"], [])
        self.assertTrue(human)
        self.assertEqual(revised, {})
        self.assertIn("复核", summary)
        self.assertIn("validation_repair", usage)

    def test_unverifiable_final_adjustment_gets_bounded_repair(self):
        invalid_quote = {"summary": "终审改分", "human_review_required": False,
                         "decisions": [{"issue_id": "AR01", "disposition": "resolved",
                                        "reason": "证据支持改分", "adjustments": [{
                                            "target_agent": "teaching_implementation",
                                            "criterion_id": "C1", "score": 3.0,
                                            "reason": "调整分项", "evidence_ref": "T1",
                                            "quote": "不存在的引文",
                                        }]}]}
        needs_review = {"summary": "避免重复改分，转人工", "human_review_required": True,
                        "decisions": [{"issue_id": "AR01", "disposition": "needs_review",
                                       "reason": "终审输入存在不一致", "adjustments": []}]}
        with patch("agents.chief_examiner.call_json", side_effect=[(invalid_quote, {}), (needs_review, {})]) as model:
            _, decisions, revised, human, _ = _final_rulings(
                [self.issue], {"teaching_implementation": {"status": "completed"}},
                {"teaching_implementation": {"score": {"value": 20}}}, {}, {"T1": "原话"},
                {"status": "needs_review"}, None,
            )

        self.assertEqual(model.call_count, 2)
        self.assertEqual(decisions[0]["disposition"], "needs_review")
        self.assertEqual(revised, {})
        self.assertTrue(human)

    def test_uncompleted_reassessment_is_returned_as_a_complete_review_decision(self):
        response = {"summary": "相关复评未完成，保留争议。", "human_review_required": False,
                    "decisions": [{"issue_id": "AR01", "disposition": "needs_review",
                                   "reason": "复评结果不完整", "adjustments": []}]}
        with patch("agents.chief_examiner.call_json", return_value=(response, {})):
            _, decisions, revised, human, _ = _final_rulings(
                [self.issue], {"teaching_implementation": {"status": "incomplete"}},
                {"teaching_implementation": {"score": {"value": 20}}}, {}, {},
                {"status": "needs_review"}, None,
            )

        self.assertEqual(decisions[0]["disposition"], "needs_review")
        self.assertEqual(revised, {})
        self.assertTrue(human)

    def test_accepted_with_score_adjustment_becomes_needs_review_without_losing_decision(self):
        response = {"summary": "接受复评并调整分数", "human_review_required": False,
                    "decisions": [{"issue_id": "AR01", "disposition": "accepted",
                                   "reason": "接受复评", "adjustments": [{
                                       "target_agent": "teaching_implementation", "criterion_id": "C1",
                                       "score": 3.0, "reason": "改分", "evidence_ref": "T1", "quote": "原话",
                                   }]}]}
        with patch("agents.chief_examiner.call_json", return_value=(response, {})) as model:
            summary, decisions, revised, human, _ = _final_rulings(
                [self.issue], {"teaching_implementation": {"status": "completed"}},
                {"teaching_implementation": {"score": {"value": 20}}}, {}, {"T1": "原话"},
                {"status": "needs_review"}, None,
            )

        self.assertEqual(model.call_count, 1)
        self.assertEqual(decisions[0]["issue_id"], "AR01")
        self.assertEqual(decisions[0]["disposition"], "needs_review")
        self.assertEqual(decisions[0]["adjustments"], [])
        self.assertTrue(human)
        self.assertEqual(revised, {})
        self.assertIn("needs_review", summary)

    def test_omitted_issue_gets_a_complete_needs_review_decision(self):
        second_issue = {"id": "AR02", "involved_agents": ["teaching_implementation"],
                        "issue": "板书与C1证据表述不一致"}
        response = {"summary": "已处理主要争议", "human_review_required": False,
                    "decisions": [{"issue_id": "AR01", "disposition": "accepted",
                                   "reason": "复评理由与原分一致", "adjustments": []}]}
        with patch("agents.chief_examiner.call_json", return_value=(response, {})):
            summary, decisions, revised, human, _ = _final_rulings(
                [self.issue, second_issue], {"teaching_implementation": {"status": "completed"}},
                {"teaching_implementation": {"score": {"value": 20}}}, {}, {},
                {"status": "needs_review"}, None,
            )

        self.assertEqual([row["issue_id"] for row in decisions], ["AR01", "AR02"])
        self.assertEqual(decisions[1]["disposition"], "needs_review")
        self.assertEqual(decisions[1]["adjustments"], [])
        self.assertTrue(human)
        self.assertEqual(revised, {})
        self.assertIn("遗漏裁定", summary)

    def test_clear_below_threshold_redline_audit_is_retained_for_chief_context(self):
        modules = {"redline_detection": {"status": "clear", "risk_review": {
            "status": "clear", "findings": [], "coverage": {"historical_redline_rule": {
                "confirmed_core_material_groups": 2, "minimum_independent_groups": 3,
                "threshold_met": False,
                "threshold_definition": "one fundamental or three independent material core groups",
            }}, "limitations": [],
        }}, "chief_examiner": {"status": "incomplete", "review": {"summary": "stale prior result"}},
            "arbitration": {"status": "incomplete"}}
        initial = {"status": "needs_review", "summary": "红线门槛不明确", "human_review_required": True,
                   "conflicts": [], "reviewed_agents": ["redline_detection"],
                   "limitations": ["redline_detection历史核心错误门槛需要人工确认"]}
        with patch("agents.chief_examiner.arbitrate", return_value=(initial, {})) as arbitrate_call:
            result, _, _ = __import__("asyncio").run(evaluate_chief(modules, {}, None))

        passed = arbitrate_call.call_args.args[0]
        self.assertIn("redline_detection", passed)
        self.assertNotIn("chief_examiner", passed)
        self.assertNotIn("arbitration", passed)
        audit = passed["redline_detection"]["risk_review"]["coverage"]["historical_redline_rule"]
        self.assertFalse(audit["threshold_met"])
        self.assertEqual(result["status"], "clear")
        self.assertFalse(result["human_review_required"])
        self.assertFalse(any("红线门槛" in row for row in result["limitations"]))


if __name__ == "__main__":
    unittest.main()
