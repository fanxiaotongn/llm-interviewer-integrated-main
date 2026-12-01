"""Regression coverage for the merged chief examiner."""

import asyncio
import json
import unittest
from unittest.mock import patch
from contextlib import ExitStack

from agents.chief_examiner import evaluate_chief
from scoring.report_builder import AGENTS, build_report
from workflow.graph import EvaluationWorkflow


def scored(module, score):
    if module == "teaching_design":
        parts = {"content_alignment": 3, "objectives_difficulties": 2, "student_method": 3}
        return {"status": "scored", "score_details": {
            "score": score, "element_assessment": {
                key: {"score": value, "reason": "首评"} for key, value in parts.items()},
        }}
    if module == "professional_identity":
        return {"status": "scored", "score_details": {
            "score": score, "element_scores": [
                {"element": element, "score": score, "max_score": 5}
                for element in ("职业认同", "职业道德", "对待学生")
            ],
        }}
    return {"status": "scored", "score_details": {"score": score}}


class ChiefReviewTests(unittest.TestCase):
    def test_thinking_score_above_ten_is_valid_under_fifteen_point_scale(self):
        modules = {
            module: scored(module, maximum * 0.5)
            for _, module, _, maximum in AGENTS
        }
        modules["thinking"] = {
            "status": "scored",
            "score_details": {
                "score": 11.4,
                "limitation": "优档文字区间9-10与满分15分",
            },
        }
        initial = {
            "status": "clear",
            "summary": "初审未发现需要裁定的实质冲突。",
            "human_review_required": False,
            "conflicts": [],
            "reviewed_agents": list(modules),
            "limitations": [],
        }

        with patch("agents.chief_examiner.arbitrate", return_value=(initial, {})):
            review, _, _ = asyncio.run(evaluate_chief(modules, {}, None))

        self.assertEqual(review["status"], "clear")
        self.assertFalse(review["human_review_required"])
        self.assertNotIn("POLICY_THINKING_BAND", {
            decision["issue_id"] for decision in review["decisions"]
        })

    def test_score_gaps_are_reported_without_reassessment(self):
        modules = {module: scored(module, maximum * 0.5) for _, module, _, maximum in AGENTS}
        modules["teaching_design"] = scored("teaching_design", 8)
        facts = {"lesson_plan": {"text": "教案只列出学习活动名称。"}}
        calls = []
        initial = {"status": "clear", "summary": "初审", "human_review_required": False,
                   "conflicts": [], "reviewed_agents": list(modules), "limitations": []}
        with patch("agents.chief_examiner.arbitrate", return_value=(initial, {})) as first, \
             patch("agents.chief_examiner.call_json") as model:
            review, scores, usage = asyncio.run(evaluate_chief(modules, facts, None))

        self.assertEqual(len(first.call_args.kwargs["score_gaps"]), 7)
        self.assertGreaterEqual(len(review["score_gap_observations"]), 1)
        self.assertFalse(any(gap["reassessment_required"] for gap in review["score_gaps"]))
        self.assertEqual(review["reassessments"], {})
        self.assertEqual(review["status"], "clear")
        self.assertFalse(review["human_review_required"])
        model.assert_not_called()
        self.assertEqual(scores, {})
        self.assertEqual(modules["teaching_design"]["score_details"]["score"], 8)
        report = build_report("candidate", {
            **modules, "chief_examiner": {"review": review, "final_assessments": scores, "usage": usage},
        }, facts=facts)
        self.assertEqual(report["summary"]["scores"]["agent6"], 8)
        self.assertEqual(report["chief_examiner"], report["arbitration"])

    def test_scope_only_gap_conflict_is_reported_without_reassessment(self):
        modules = {
            "thinking": scored("thinking", 12),
            "teaching_design": scored("teaching_design", 4),
        }
        initial = {
            "status": "needs_review",
            "summary": "跨维度分差需复核",
            "human_review_required": True,
            "conflicts": [{
                "id": "AR01",
                "category": "score_contract",
                "issue": "thinking与teaching_design存在较大分差",
                "involved_agents": ["thinking", "teaching_design"],
                "disposition": "uncertain",
                "rationale": "两个Agent评价对象不同，分差仅反映评价范围不同。",
                "upstream_feedback": [],
            }],
            "upstream_feedback": [],
            "reviewed_agents": list(modules),
            "limitations": [],
        }
        with patch("agents.chief_examiner.arbitrate", return_value=(initial, {})), \
             patch("agents.chief_examiner.call_json") as model:
            review, _, _ = asyncio.run(evaluate_chief(modules, {}, None))

        self.assertEqual(review["status"], "clear")
        self.assertFalse(review["human_review_required"])
        self.assertEqual(review["reassessments"], {})
        self.assertEqual(review["initial_review"]["conflicts"], [])
        self.assertIn("不触发评分Agent复评", review["summary"])
        model.assert_not_called()

    def test_final_unverifiable_quote_preserves_reassessment_and_marks_review(self):
        modules = {"professional_identity": scored("professional_identity", 2.5),
                   "teaching_design": scored("teaching_design", 8)}
        initial = {"status": "needs_review", "summary": "初审发现证据冲突", "human_review_required": True,
                   "conflicts": [{"id": "AR01", "category": "evidence",
                                  "issue": "教学设计分项与教案证据存在冲突",
                                  "involved_agents": ["professional_identity", "teaching_design"],
                                  "positions": [], "evidence_refs": [],
                                  "disposition": "recheck_required", "rationale": "需复核原始证据",
                                  "upstream_feedback": []}],
                   "upstream_feedback": [], "reviewed_agents": list(modules), "limitations": []}

        def judge(system, user, env_file):
            payload = json.loads(user)
            issue = payload["issues"][0]["id"]
            if "dimension" in payload:
                changes = [{"criterion_id": "student_method", "score": 2.5, "reason": "调整"}] if (
                    payload["dimension"] == "teaching_design") else []
                return {"reason": "确认分项", "changes": changes, "positions": [
                    {"issue_id": issue, "assessment": "own_scoring_error", "reason": "核查后修正"},
                ]}, {}
            return {"summary": "终审", "human_review_required": False, "decisions": [{
                "issue_id": issue, "disposition": "resolved", "reason": "拟改分",
                "adjustments": [{"target_agent": "teaching_design", "criterion_id": "student_method",
                                 "evidence_ref": "LESSON_PLAN", "quote": "不存在的引文", "score": 1.5,
                                 "reason": "需要核查"}],
            }]}, {}

        with patch("agents.chief_examiner.arbitrate", return_value=(initial, {})), \
             patch("agents.chief_examiner.call_json", side_effect=judge):
            review, _, _ = asyncio.run(evaluate_chief(modules, {"lesson_plan": {"text": "教案"}}, None))
        self.assertTrue(review["human_review_required"])
        self.assertEqual(review["status"], "needs_review")
        self.assertEqual(review["score_history"]["teaching_design"]["final"], 7.5)



    def test_redline_receives_all_scoring_nodes_before_chief(self):
        node_names = ("professional_identity", "psychological_quality", "appearance", "verbal",
                      "thinking", "design", "implementation", "evaluation")
        expected = {module for _, module, _, _ in AGENTS}
        seen = []

        def redline(facts, env_file, *, agent_outputs):
            self.assertEqual(set(agent_outputs), expected)
            seen.append("redline")
            return {"status": "clear", "findings": [], "limitations": []}, {}

        async def chief(agent_outputs, facts, env_file):
            self.assertEqual(set(agent_outputs), expected | {"redline_detection"})
            self.assertEqual(seen, ["redline"])
            seen.append("chief")
            return {"status": "clear"}, {}, {}

        with ExitStack() as stack:
            stack.enter_context(patch("workflow.graph._speaker_role_node", return_value={}))
            for (_, module, _, maximum), node in zip(AGENTS, node_names):
                stack.enter_context(patch(f"workflow.graph._{node}_node", return_value={
                    "agent_outputs": {module: scored(module, maximum * 0.5)},
                }))
            stack.enter_context(patch("agents.redline_detection.scan_candidate_material", side_effect=redline))
            stack.enter_context(patch("agents.chief_examiner.evaluate_chief", side_effect=chief))
            result = asyncio.run(EvaluationWorkflow().run_candidate(
                "candidate", {}, None, enabled_agents=list(expected | {"redline_detection", "chief_examiner"}),
            ))
        self.assertEqual(seen, ["redline", "chief"])
        self.assertEqual(result["modules"]["chief_examiner"]["status"], "clear")
