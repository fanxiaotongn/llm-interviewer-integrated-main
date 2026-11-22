"""evaluation.json v2 的离线契约与八维映射。"""

from __future__ import annotations

import unittest

from scoring.report_builder import AGENTS, build_report, empty_report


class ReportBuilderTests(unittest.TestCase):
    def test_empty_report_uses_one_shape_for_all_eight_agents(self) -> None:
        report = empty_report("candidate")
        self.assertEqual(report["schema_version"], "2.0")
        self.assertEqual(list(report["agents"]), [f"agent{i}" for i in range(1, 9)])
        shapes = [tuple(value) for value in report["agents"].values()]
        self.assertTrue(all(shape == shapes[0] for shape in shapes))
        self.assertEqual(report["summary"]["max_score"], 100)
        self.assertIsNone(report["summary"]["total_score"])

    def test_partial_qwen_failure_keeps_evidence_but_no_total(self) -> None:
        raw = {
            "appearance": {
                "status": "incomplete",
                "evidence": [
                    {"unit_id": "unit_001", "observation": {
                        "dimension_id": "dress", "evidence_list": [{
                            "absolute_time": "10 - 15 秒", "observation": "衣着整洁",
                        }],
                    }},
                    {"unit_id": "unit_002", "observation": {
                        "status": "error", "error": "HTTP 403",
                    }},
                ],
                "score_details": {"status": "incomplete", "score": None, "reason": "单元缺失"},
            },
            "thinking": {
                "status": "scored",
                "evidence": {"positive_evidence": [{
                    "stage": "defense", "start": 45, "end": 46,
                    "quote": "回答问题", "interpretation": "切题",
                }], "_scoring_context": {"huge_input": "do not repeat"}},
                "score_details": {"score": 11.2, "level": "优", "element_scores": [{
                    "element": "思维缜密、富有条理", "score": 2.4, "max_score": 3,
                    "reason": "分析清楚", "evidence": ["回答问题"],
                }]},
            },
        }
        facts = {"teaching_units": {"items": [{
            "unit_id": "unit_001", "assets": {"video": "unit_001.mp4"},
        }]}, "transcript": {"items": [{"stage": "defense"}]}}
        report = build_report("candidate", raw, facts=facts)
        self.assertEqual(report["status"], "incomplete")
        self.assertIsNone(report["summary"]["total_score"])
        self.assertEqual(report["summary"]["incomplete_agents"], ["agent3"])
        self.assertEqual(report["agents"]["agent3"]["input_coverage"]["units"]["failed"], ["unit_002"])
        self.assertEqual(report["agents"]["agent3"]["evidence"][0]["source"]["asset"], "unit_001.mp4")
        self.assertIsNone(report["agents"]["agent3"]["score"]["value"])
        self.assertIn("证据不完整，暂不能评分", report["agents"]["agent3"]["assessment"]["summary"])
        self.assertEqual(report["agents"]["agent5"]["criteria"][0]["evidence_ids"], ["E01"])
        self.assertEqual(report["agents"]["agent5"]["score"]["value"], 11.2)
        self.assertEqual(report["agents"]["agent1"]["score"]["method"], "weighted_average")
        self.assertEqual(report["agents"]["agent5"]["score"]["method"], "sum")
        self.assertNotIn("huge_input", str(report))

    def test_agent7_and_agent8_scores_are_not_lost(self) -> None:
        report = build_report("candidate", {
            "teaching_implementation": {
                "status": "scored", "evidence": {"evidence": [{
                    "id": 11, "name": "板书内容与结构", "status": "明确支持",
                    "source": "board_visual", "visible_evidence": [{
                        "timestamp": 12.5, "description": "板书清晰",
                    }],
                }, {
                    "id": 12, "name": "板书视觉呈现", "status": "部分支持",
                    "source": "board_visual", "visible_evidence": [{
                        "timestamp": 14.0, "description": "布局尚可",
                    }],
                }], "board_images": [{"timestamp": 12.5, "path": "board.jpg"}]},
                "score_details": {"score": 25.5, "dimensions": [{
                    "id": "board", "name": "板书", "score": 7.5, "max_score": 8,
                    "supporting_evidence_ids": [11],
                    "why_not_higher_band": "板书布局仍有局部不足",
                }]},
            },
            "teaching_evaluation": {
                "status": "scored", "score_details": {
                    "process_evaluation": {"score": 3.2, "reason": "反馈具体", "evidence": [{
                        "time": "12.3", "quote": "非常好", "interpretation": "给出反馈",
                    }]},
                    "effect_evaluation": {"score": 3.0, "reason": "进行了回顾", "evidence": []},
                },
            },
        })
        self.assertEqual(report["agents"]["agent7"]["score"]["value"], 25.5)
        self.assertEqual(report["agents"]["agent7"]["criteria"][0]["evidence_ids"], ["E01"])
        self.assertEqual(len(report["agents"]["agent7"]["evidence"]), 2)
        self.assertIn("板书布局仍有局部不足", report["agents"]["agent7"]["criteria"][0]["reason"])
        self.assertEqual(report["agents"]["agent7"]["evidence"][0]["source"]["assets"], ["board.jpg"])
        self.assertEqual(report["agents"]["agent8"]["score"]["value"], 6.2)
        self.assertEqual([row["score"] for row in report["agents"]["agent8"]["criteria"]], [3.2, 3.0])
        self.assertEqual(len(report["agents"]["agent8"]["evidence"]), 1)
        self.assertIn("过程性评价3.2/5分", report["agents"]["agent8"]["assessment"]["summary"])

    def test_total_exists_only_after_all_eight_scores(self) -> None:
        complete = {
            module: {"status": "scored", "score_details": {"score": maximum}}
            for _, module, _, maximum in AGENTS
        }
        report = build_report("candidate", complete)
        self.assertEqual(report["status"], "scored")
        self.assertEqual(report["summary"]["total_score"], 100)
        del complete["verbal"]
        partial = build_report("candidate", complete)
        self.assertEqual(partial["status"], "partial")
        self.assertIsNone(partial["summary"]["total_score"])

    def test_agent6_criteria_link_to_their_evidence_group(self) -> None:
        report = build_report("candidate", {"teaching_design": {
            "status": "scored",
            "evidence": {"evidence_items": [
                {"id": 1, "name": "课程与教材对齐", "evidence": ["围绕教材"]},
                {"id": 5, "name": "教学目标具体可测", "evidence": ["提出目标"]},
                {"id": 9, "name": "情境与问题设计", "evidence": ["设计问题"]},
            ]},
            "score_details": {"score": 7.0, "element_assessment": {
                "content_alignment": {"score": 3.0},
                "objectives_difficulties": {"score": 2.0},
                "student_method": {"score": 2.0},
            }},
        }})
        self.assertEqual([row["evidence_ids"] for row in report["agents"]["agent6"]["criteria"]], [
            ["E01"], ["E02"], ["E03"],
        ])

    def test_unstructured_multimodal_observation_is_not_dropped(self) -> None:
        report = build_report("candidate", {"verbal": {
            "status": "incomplete", "evidence": [{
                "unit_id": "unit_001", "observation": {"summary": "语速较稳", "unexpected": True},
            }], "score_details": {"reason": "观察结构不完整"},
        }})
        agent = report["agents"]["agent4"]
        self.assertEqual(agent["input_coverage"]["units"]["unstructured"], ["unit_001"])
        self.assertIn("语速较稳", agent["evidence"][0]["observation"])
        self.assertIn("待复核", agent["assessment"]["summary"])

    def test_keyframe_fallback_is_visible_in_report(self) -> None:
        report = build_report("candidate", {"appearance": {
            "status": "incomplete", "evidence": [{
                "unit_id": "unit_005", "input_mode": "keyframes_due_to_video_size",
                "observation": {"status": "error", "error": "HTTP 403"},
            }],
        }})
        agent = report["agents"]["agent3"]
        self.assertEqual(agent["input_coverage"]["units"]["keyframe_fallback"], ["unit_005"])
        self.assertTrue(any("动态行为证据受限" in warning for warning in agent["warnings"]))


if __name__ == "__main__":
    unittest.main()
