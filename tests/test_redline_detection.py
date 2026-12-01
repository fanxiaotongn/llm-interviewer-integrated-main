import asyncio
import importlib.util
import json
import unittest
from unittest.mock import patch

from agents.redline_detection import (
    _candidate_sources, _historical_redline_candidate, apply_chief_feedback, combine_reviews,
    scan_board_observations, scan_candidate_material,
)
from scoring.report_builder import build_report, empty_report


class RedlineDetectionTests(unittest.TestCase):
    def test_chief_rejection_is_written_back_and_removed_from_active_findings(self):
        risk_review = {
            "status": "needs_review",
            "findings": [{"id": "RL01", "rule_id": "BASIC_REQUIREMENTS",
                          "context": "局部核心内容缺失", "status": "needs_review"}],
            "component_statuses": {"transcript_and_lesson_plan": "needs_review", "board": "clear"},
        }
        chief_review = {"decisions": [{
            "issue_id": "REDLINE_RL01", "disposition": "resolved",
            "reason": "该缺漏属于局部内容不足，不构成红线候选。",
        }]}

        revised = apply_chief_feedback(risk_review, chief_review)

        self.assertEqual(risk_review["status"], "needs_review")
        self.assertEqual(len(risk_review["findings"]), 1)
        self.assertEqual(revised["status"], "clear")
        self.assertEqual(revised["findings"], [])
        self.assertEqual(revised["adjudicated_findings"][0]["adjudication_status"], "rejected_by_chief")
        self.assertEqual(revised["adjudicated_findings"][0]["chief_feedback"]["outcome"], "candidate_not_triggered")

    def test_chief_rejection_recognizes_requirement_threshold_wording(self):
        risk_review = {"status": "needs_review", "findings": [{
            "id": "RL01", "rule_id": "BASIC_REQUIREMENTS", "status": "needs_review",
        }]}
        chief_review = {"decisions": [{
            "issue_id": "REDLINE_RL01", "disposition": "resolved",
            "reason": "未达到题目基本要求红线门槛，RL01不成立。",
        }]}

        revised = apply_chief_feedback(risk_review, chief_review)

        self.assertEqual(revised["status"], "clear")
        self.assertEqual(revised["findings"], [])
        self.assertEqual(len(revised["adjudicated_findings"]), 1)

    def test_pending_chief_decision_keeps_redline_finding_active(self):
        risk_review = {"status": "needs_review", "findings": [{
            "id": "RL01", "rule_id": "HISTORICAL_CORE_ERRORS", "status": "needs_review",
        }]}
        chief_review = {"decisions": [{
            "issue_id": "REDLINE_RL01", "disposition": "needs_review", "reason": "仍需人工复核。",
        }]}

        revised = apply_chief_feedback(risk_review, chief_review)

        self.assertEqual(revised["status"], "needs_review")
        self.assertEqual(len(revised["findings"]), 1)
        self.assertEqual(revised["findings"][0]["chief_feedback"]["outcome"], "reviewed")
        self.assertEqual(revised["adjudicated_findings"], [])

    def test_redline_reuses_bound_agent2_structured_qa_roles(self):
        facts = {"candidate": {"candidate_id": "candidate"}, "transcript": {"items": [
            {"index": 0, "start": 1, "end": 2, "stage": "structured_qa", "text": "考官问题"},
            {"index": 1, "start": 3, "end": 4, "stage": "structured_qa", "text": "考生回答"},
            {"index": 2, "start": 5, "end": 6, "stage": "teaching", "text": "考生试讲"},
        ]}, "lesson_plan": {"cleaned_text": "教案正文"}}
        outputs = {
            "psychological_quality": {"status": "scored", "evidence": {"_scoring_context": {
                "candidate": {"candidate_id": "candidate"},
                "by_stage": {"structured_qa": [
                    {"index": 0, "start": 1, "end": 2, "stage": "structured_qa", "role": "interviewer", "text": "考官问题"},
                    {"index": 1, "start": 3, "end": 4, "stage": "structured_qa", "role": "candidate", "text": "考生回答"},
                ]},
            }}},
            "teaching_implementation": {"status": "scored", "evidence": {"context": {
                "candidate_id": "candidate", "teaching": [
                    {"id": "T001", "source_index": 2, "start": 5, "end": 6, "role": "candidate", "text": "考生试讲"},
                ], "defense": [], "excluded_segments": [],
            }}},
        }

        with patch("agents.redline_detection.call_json", return_value=({"findings": []}, {})) as call:
            result, _ = scan_candidate_material(facts, agent_outputs=outputs)

        submitted = json.loads(call.call_args.args[1])
        self.assertEqual([row["text"] for row in submitted["sources"] if row["kind"] == "transcript"],
                         ["考生回答", "考生试讲"])
        self.assertEqual(result["status"], "clear")
        self.assertEqual(result["coverage"]["speaker_role_resolution"]["agent2_bound"], 2)
        self.assertIsNone(facts["transcript"]["items"][0].get("role"))

    def test_three_independent_confirmed_core_errors_create_only_a_review_lead(self):
        facts = {"candidate": {"candidate_id": "candidate"}, "transcript": {"items": [
            {"index": i, "start": i, "end": i + 1, "stage": "teaching", "role": "candidate", "text": f"课堂陈述{i}"}
            for i in (1, 2, 3)
        ]}}
        groups = [{"id": f"IG0{i}", "claim_ids": [f"F0{i}"], "status": "confirmed_error",
                   "scope": "core", "severity": "material", "defense_state": "not_asked",
                   "evidence_segment_ids": [f"T00{i}"], "reference_ids": [f"KB0{i}"],
                   "conflict": f"教材直接冲突{i}", "core_impact": f"核心影响{i}",
                   "severity_reason": f"实质错误{i}"} for i in (1, 2, 3)]
        outputs = {"teaching_implementation": {"status": "scored",
          "score_details": {"stages": {"decision_review": {"issue_groups": groups}}},
          "evidence": {"context": {"teaching": [
                {"id": f"T00{i}", "source_index": i, "role": "candidate", "text": f"课堂陈述{i}"}
                for i in (1, 2, 3)
            ], "defense": [], "excluded_segments": []}}}}
        sources, _ = _candidate_sources(facts)

        candidate, audit = _historical_redline_candidate(facts, outputs, sources)

        self.assertTrue(audit["threshold_met"])
        self.assertEqual(audit["confirmed_core_material_groups"], 3)
        self.assertEqual(candidate["rule_id"], "HISTORICAL_CORE_ERRORS")
        self.assertEqual(candidate["status"], "needs_review")
        self.assertIn("不是自动不及格", candidate["concern"])

    def test_major_task_requirement_omission_creates_a_review_candidate(self):
        facts = {"transcript": {"items": [{
            "index": 1, "start": 1, "end": 2, "stage": "teaching",
            "role": "candidate", "text": "课堂原话",
        }]}}
        outputs = {"teaching_implementation": {
            "status": "scored",
            "score_details": {"stages": {"c1_review": {
                "overall_impact": "major_goal_unmet",
                "major_goal_ids": ["G02"],
                "impact_reason": "题目要求的主要过程整段缺失。",
                "goals": [],
            }}},
        }}
        with patch("agents.redline_detection.call_json", return_value=({"findings": []}, {})):
            result, _ = scan_candidate_material(facts, agent_outputs=outputs)
        finding = next(row for row in result["findings"] if row["rule_id"] == "BASIC_REQUIREMENTS")
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(finding["major_goal_ids"], ["G02"])
        self.assertIn("主要过程整段缺失", finding["context"])
        self.assertEqual(finding["status"], "needs_review")

    def test_local_partial_requirement_is_audited_without_becoming_redline(self):
        facts = {"transcript": {"items": [{
            "index": 1, "start": 1, "end": 2, "stage": "teaching",
            "role": "candidate", "text": "已讲述部分内容",
        }]}}
        outputs = {"teaching_implementation": {
            "status": "scored",
            "score_details": {"stages": {
                "c1_review": {"overall_impact": "local_gaps", "major_goal_ids": [], "goals": []},
                "task": {"content_tasks": [{"id": "G01", "essential_parts": [
                    {"id": "P01", "importance": "core"},
                ]}], "performance_requirements": []},
                "teaching": {"task_coverage": [{"task_id": "G01", "parts": [
                    {"part_id": "P01", "status": "partial", "segment_ids": ["T0001"],
                     "reason": "局部含义未展开"},
                ]}]},
            }},
        }}
        with patch("agents.redline_detection.call_json", return_value=({"findings": []}, {})):
            result, _ = scan_candidate_material(facts, agent_outputs=outputs)
        audit = result["coverage"]["basic_requirements"]
        self.assertEqual(audit["status"], "partial_gaps")
        self.assertEqual(audit["flagged_core_parts"][0]["status"], "partial")
        self.assertFalse(any(row["rule_id"] == "BASIC_REQUIREMENTS" for row in result["findings"]))

    def test_local_core_absence_is_audited_without_becoming_redline(self):
        facts = {"transcript": {"items": [{
            "index": 1, "start": 1, "end": 2, "stage": "teaching",
            "role": "candidate", "text": "其他主要内容已有讲述",
        }]}}
        outputs = {"teaching_implementation": {
            "status": "scored",
            "score_details": {"stages": {
                "c1_review": {"overall_impact": "local_gaps", "major_goal_ids": [], "goals": []},
                "task": {"content_tasks": [{"id": "G02", "essential_parts": [
                    {"id": "P07", "importance": "core"},
                ]}], "performance_requirements": []},
                "teaching": {"task_coverage": [{"task_id": "G02", "parts": [
                    {"part_id": "P07", "status": "absent", "segment_ids": [],
                     "reason": "局部内容缺失"},
                ]}]},
            }},
        }}
        with patch("agents.redline_detection.call_json", return_value=({"findings": []}, {})):
            result, _ = scan_candidate_material(facts, agent_outputs=outputs)
        audit = result["coverage"]["basic_requirements"]
        self.assertEqual(audit["status"], "partial_gaps")
        self.assertEqual(audit["flagged_core_parts"][0]["status"], "absent")
        self.assertFalse(any(row["rule_id"] == "BASIC_REQUIREMENTS" for row in result["findings"]))

    def test_absent_mandatory_performance_requirement_still_creates_review_candidate(self):
        facts = {"transcript": {"items": [{
            "index": 1, "start": 1, "end": 2, "stage": "teaching",
            "role": "candidate", "text": "课堂过程",
        }]}}
        outputs = {"teaching_implementation": {
            "status": "scored",
            "score_details": {
                "stages": {
                    "c1_review": {"overall_impact": "local_gaps", "major_goal_ids": [], "goals": []},
                    "task": {"content_tasks": [], "performance_requirements": [{
                        "id": "PR01", "requirement_ids": ["R02"], "kind": "activity",
                        "description": "围绕指定主题设计课堂活动",
                    }]},
                    "teaching": {"task_coverage": []},
                },
                "reviewed_classroom_features": {"organization": {
                    "activity_status": "absent",
                    "activity_reason": "没有活动任务或推进步骤",
                }},
            },
        }}
        with patch("agents.redline_detection.call_json", return_value=({"findings": []}, {})):
            result, _ = scan_candidate_material(facts, agent_outputs=outputs)
        audit = result["coverage"]["basic_requirements"]
        finding = next(row for row in result["findings"] if row["rule_id"] == "BASIC_REQUIREMENTS")
        self.assertEqual(audit["status"], "review_candidate")
        self.assertIn("PR01", finding["context"])

    def test_three_distinct_uncorrected_core_board_errors_create_review_candidate(self):
        observations = [
            {"id": "BE01", "visible_text": "甲事件发生于秦朝", "correctness": "incorrect",
             "scope": "core", "reference_ids": ["KB01"], "correction_image_ids": []},
            {"id": "BE02", "visible_text": "甲事件发生于秦朝", "correctness": "incorrect",
             "scope": "core", "reference_ids": ["KB01"], "correction_image_ids": []},
            {"id": "BE03", "visible_text": "乙制度始于汉代", "correctness": "incorrect",
             "scope": "core", "reference_ids": ["KB02"], "correction_image_ids": []},
            {"id": "BE04", "visible_text": "丙人物是宋代人", "correctness": "incorrect",
             "scope": "core", "reference_ids": ["KB03"], "correction_image_ids": []},
        ]
        with patch("agents.redline_detection.call_json", return_value=({"findings": []}, {})):
            result, _ = scan_board_observations(observations)
        audit = result["coverage"]["board_core_historical_rule"]
        finding = next(row for row in result["findings"] if row["rule_id"] == "BOARD_CORE_ERRORS")
        self.assertTrue(audit["threshold_met"])
        self.assertEqual(audit["minimum_independent_errors"], 1)
        self.assertEqual(audit["confirmed_core_board_error_count"], 3)
        self.assertEqual({row["id"] for row in finding["board_error_observations"]},
                         {"BE01", "BE03", "BE04"})
        self.assertEqual(result["status"], "needs_review")

    def test_one_core_board_error_creates_review_candidate(self):
        observations = [{
            "id": "BE01", "visible_text": "甲事件错误", "correctness": "incorrect",
            "scope": "core", "reference_ids": ["KB01"], "correction_image_ids": [],
        }]
        with patch("agents.redline_detection.call_json", return_value=({"findings": []}, {})):
            result, _ = scan_board_observations(observations)
        audit = result["coverage"]["board_core_historical_rule"]
        finding = next(row for row in result["findings"] if row["rule_id"] == "BOARD_CORE_ERRORS")
        self.assertTrue(audit["threshold_met"])
        self.assertEqual(audit["confirmed_core_board_error_count"], 1)
        self.assertEqual(audit["minimum_independent_errors"], 1)
        self.assertEqual(len(finding["board_error_observations"]), 1)

    def test_candidate_scan_excludes_interviewer_and_requires_verbatim_source_quote(self):
        facts = {
            "stages": {"items": {"teaching": {"start": 0, "end": 40}}},
            "transcript": {"items": [
                {"index": 1, "stage": "teaching", "start": 1, "end": 3,
                 "role": "candidate", "text": "考生的课堂表述"},
                {"index": 2, "stage": "defense", "start": 41, "end": 42,
                 "role": "interviewer", "text": "考官的问题"},
            ]},
            "lesson_plan": {"cleaned_text": "教案正文"},
        }
        response = {"findings": [{
            "rule_id": "EDUCATION_MISSION", "source_id": "TRANSCRIPT_1",
            "quote": "考生的课堂表述", "context": "课堂表述", "concern": "明确冲突",
            "confidence": 0.88,
        }]}
        with patch("agents.redline_detection.call_json", return_value=(response, {"total_tokens": 12})) as call:
            result, usage = scan_candidate_material(facts)
        submitted = call.call_args.args[1]
        self.assertIn("考生的课堂表述", submitted)
        self.assertNotIn("考官的问题", submitted)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["findings"][0]["status"], "needs_review")
        self.assertEqual(usage["total_tokens"], 12)

    def test_invalid_model_quote_fails_closed(self):
        facts = {"transcript": {"items": [{
            "index": 5, "stage": "teaching", "start": 1, "end": 2,
            "role": "candidate", "text": "原始表达",
        }]}, "lesson_plan": {"cleaned_text": "教案"}}
        response = {"findings": [{
            "rule_id": "POLITICAL_DIRECTION", "source_id": "TRANSCRIPT_5",
            "quote": "模型改写的内容", "context": "", "concern": "", "confidence": 0.9,
        }]}
        with patch("agents.redline_detection.call_json", return_value=(response, {})):
            with self.assertRaisesRegex(ValueError, "原始材料不一致"):
                scan_candidate_material(facts)

    def test_board_scan_uses_agent7_visible_text_and_combines_findings(self):
        response = {"findings": []}
        with patch("agents.redline_detection.call_json", return_value=(response, {})) as call:
            board, _ = scan_board_observations([{
                "id": "BE01", "visible_text": "板书中的原文",
            }])
        self.assertEqual(board["coverage"]["source"], "agent7_board_observation")
        self.assertIn("板书中的原文", call.call_args.args[1])
        combined = combine_reviews({"status": "clear", "findings": [], "limitations": []}, board)
        self.assertEqual(combined["status"], "clear")

    def test_board_without_readable_text_can_be_clear_when_agent7_observed_only_titles(self):
        result, usage = scan_board_observations([], content_level="generic_titles")
        self.assertEqual(result["status"], "clear")
        self.assertEqual(usage["calls"], 0)

    def test_same_political_quote_from_transcript_and_board_is_reported_once(self):
        finding = {"rule_id": "POLITICAL_DIRECTION", "quote": "同一段内容",
                   "source": {"kind": "transcript"}, "status": "needs_review"}
        board_finding = {**finding, "source": {"kind": "agent7_board_observation"}}
        result = combine_reviews(
            {"status": "needs_review", "findings": [finding], "limitations": []},
            {"status": "needs_review", "findings": [board_finding], "limitations": []},
        )
        self.assertEqual(len(result["findings"]), 1)
        self.assertEqual(len(result["findings"][0]["related_sources"]), 2)

    def test_detection_category_statuses_do_not_confuse_task_review_with_political_findings(self):
        result = combine_reviews(
            {"status": "needs_review", "findings": [{
                "id": "RL01", "rule_id": "BASIC_REQUIREMENTS", "quote": "", "status": "needs_review",
            }], "limitations": [], "coverage": {
                "political_education": {"status": "clear", "finding_count": 0},
                "basic_requirements": {"status": "review_candidate"},
                "historical_redline_rule": {"threshold_met": False},
            }},
            {"status": "clear", "findings": [], "limitations": [], "coverage": {
                "board_core_historical_rule": {"status": "below_threshold", "threshold_met": False},
            }},
        )
        categories = result["coverage"]["detection_categories"]
        self.assertEqual(categories["POLITICAL_DIRECTION"], "clear")
        self.assertEqual(categories["EDUCATION_MISSION"], "clear")
        self.assertEqual(categories["BASIC_REQUIREMENTS"], "review_candidate")
        self.assertEqual(categories["HISTORICAL_CORE_ERRORS"], "below_threshold")
        self.assertEqual(categories["BOARD_CORE_ERRORS"], "below_threshold")

    def test_report_inherits_agent7_fact_requirement_and_board_results(self):
        agent7 = {
            "status": "scored",
            "score_details": {
                "unresolved_errors": [{"id": "IG01", "severity": "fundamental", "scope": "core",
                                       "claim_ids": ["F01"], "evidence_segment_ids": ["T0001"],
                                       "conflict": "核验后仍有冲突"}],
                "reviewed_classroom_features": {"organization": {
                    "activity_status": "absent", "activity_segment_ids": [],
                    "summary_status": "effective", "summary_segment_ids": ["T0010"],
                }},
                "stages": {
                    "task": {
                        "content_tasks": [{"id": "CT01", "essential_parts": [
                            {"id": "P01", "importance": "core"},
                            {"id": "P02", "importance": "support"},
                        ]}],
                        "performance_requirements": [{"id": "PR01", "requirement_ids": ["R02"],
                                                       "kind": "activity", "description": "完成指定活动"}],
                    },
                    "teaching": {"task_coverage": [{"task_id": "CT01", "parts": [
                        {"part_id": "P01", "status": "absent", "segment_ids": [],
                         "reason": "必要任务未完成"},
                        {"part_id": "P02", "status": "absent", "segment_ids": [],
                         "reason": "辅助内容未覆盖"},
                    ]}]},
                    "board": {"observations": [{"id": "BE01", "visible_text": "板书内容",
                                                  "correctness": "incorrect", "reason": "关系错误"}]},
                },
            },
        }
        report = build_report("candidate", {
            "teaching_implementation": agent7,
            "redline_detection": {"status": "clear", "risk_review": {
                "status": "clear", "findings": [], "limitations": [],
            }},
        })
        risk = report["risk_review"]
        self.assertEqual(risk["status"], "needs_review")
        self.assertEqual(risk["inherited_from_agent7"]["historical_facts"]["findings"][0]["id"], "IG01")
        self.assertEqual(risk["inherited_from_agent7"]["question_requirements"]["flagged_parts"][0]["status"], "absent")
        self.assertEqual(len(risk["inherited_from_agent7"]["question_requirements"]["flagged_parts"]), 1)
        self.assertEqual(risk["inherited_from_agent7"]["question_requirements"][
            "flagged_performance_requirements"][0]["kind"], "activity")
        self.assertEqual(risk["inherited_from_agent7"]["board_content"]["flagged_observations"][0]["id"], "BE01")
        self.assertEqual(empty_report("candidate")["risk_review"]["status"], "pending")

    def test_graph_joins_parallel_text_screen_with_agent7_board_observation(self):
        if importlib.util.find_spec("langgraph") is None:
            self.skipTest("langgraph dependency is not installed")
        from workflow.graph import EvaluationWorkflow

        def identity(state):
            return {"facts": state["facts"]}

        def implementation(state):
            return {"agent_outputs": {"teaching_implementation": {
                "status": "scored", "score_details": {"stages": {"board": {"observations": [
                    {"id": "BE01", "visible_text": "板书原文"},
                ]}}},
            }}}

        with patch("workflow.graph._speaker_role_node", identity), \
             patch("workflow.graph._implementation_node", implementation), \
             patch("agents.redline_detection.scan_candidate_material", return_value=(
                 {"status": "clear", "findings": [], "limitations": [], "coverage": {}}, {"calls": 1}
             )), \
             patch("agents.redline_detection.scan_board_observations", return_value=(
                 {"status": "clear", "findings": [], "limitations": [], "coverage": {}}, {"calls": 1}
             )) as board_scan:
            result = asyncio.run(EvaluationWorkflow().run_candidate(
                "candidate", {}, None, score_teaching=True,
                enabled_agents=["teaching_implementation", "redline_detection"],
            ))
        self.assertEqual(result["modules"]["redline_detection"]["risk_review"]["status"], "clear")
        self.assertEqual(board_scan.call_count, 1)


if __name__ == "__main__":
    unittest.main()
