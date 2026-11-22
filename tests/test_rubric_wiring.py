"""八维 rubric 接线的离线回归检查；不调用任何模型 API。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import agent6_design, agent7_legacy as agent7_implementation, agent8_evaluation
from agents.agent3_appearance import prepare as prepare_appearance
from agents.agent4_verbal import prepare as prepare_verbal
from agents.text_dimension_common import CALIBRATION, SCORING_FRAMEWORK
from config.rubrics.loader import load_rubric as _active_rubric

def load_rubric(name):
    # Historical five-part tests explicitly pin their retained policy.
    if name == "teaching_implementation":
        return json.loads((Path(__file__).resolve().parents[1] / "config/rubrics/agent7_implementation_legacy.json").read_text(encoding="utf-8"))
    return _active_rubric(name)

from scoring.teacher_interview_experiment import SCORING_FRAMEWORK as LEGACY_FRAMEWORK
from scoring.agent_scorer import load_scoring_rubric, score_module
from workflow.graph import _design_node, _implementation_node, _verbal_node
from workflow.runner import run_candidate_workflow
import run_pipeline
from test_agent7_c1 import c1_case, formal_case


class RubricWiringTests(unittest.TestCase):
    def setUp(self):
        from scoring.agent_scorer import RUBRIC_FILES
        patcher = patch.dict(RUBRIC_FILES, {"teaching_implementation": "agent7_implementation_legacy.json"})
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _valid_agent7_scoring_case() -> tuple[list[dict], dict]:
        return formal_case()

    def test_all_eight_rubrics_have_active_scoring_criteria(self) -> None:
        modules = (
            "professional_identity", "psychological_quality", "appearance", "verbal",
            "thinking_quality", "teaching_design", "teaching_implementation", "teaching_evaluation",
        )
        for module in modules:
            rubric = load_rubric(module)
            self.assertIsInstance(rubric, dict)
        for module in ("appearance", "verbal", "teaching_implementation", "teaching_evaluation"):
            scoring = load_scoring_rubric(module)
            self.assertEqual(sum(row["max_score"] for row in scoring["dimensions"]), scoring["max_score"])
            for row in scoring["dimensions"]:
                levels = row.get("performance_levels") or row.get("levels")
                self.assertTrue(levels)
                if isinstance(levels, list):
                    self.assertTrue(all(level.get("description") for level in levels))

    def test_agent3_agent4_rubrics_preserve_v3_modules(self) -> None:
        source_path = Path(__file__).resolve().parents[1] / "config" / "rubrics" / "appearance_verbal_scoring_v3.json"
        source = json.loads(source_path.read_text(encoding="utf-8"))
        for module, source_id, maximum in (
            ("appearance", "appearance_manner", 5),
            ("verbal", "verbal_expression", 15),
        ):
            payload = load_rubric(module)
            self.assertEqual(payload["max_score"], maximum)
            self.assertEqual(len(payload["modules"]), 1)
            self.assertEqual(payload["modules"][0]["module_id"], source_id)
            self.assertTrue(payload["rubric_version"].endswith("v3.4_final"))
            self.assertEqual(sum(d["max_score"] for d in payload["modules"][0]["dimensions"]), payload["max_score"])
            scoring = load_scoring_rubric(module)
            self.assertEqual(scoring["max_score"], maximum)
            self.assertEqual(scoring["rubric_version"], payload["rubric_version"])
        self.assertNotIn("acoustic_features", load_rubric("appearance"))
        self.assertTrue(load_rubric("verbal")["acoustic_features"]["description"])

    def test_text_agents_share_json_with_legacy_aggregator(self) -> None:
        for name, framework in SCORING_FRAMEWORK.items():
            self.assertEqual(framework, LEGACY_FRAMEWORK[name])
            self.assertTrue(CALIBRATION["dimensions"][name])

    def test_multimodal_prompts_and_asset_paths(self) -> None:
        facts = {
            "_asset_root": str(Path("outputs/example").resolve()),
            "teaching_units": {"items": [{
                "unit_id": "unit_001", "start": 0, "end": 10,
                "assets": {"video": "processed/unit_assets/unit_001/video.mp4", "audio": "processed/unit_assets/unit_001/audio.wav"},
            }]},
        }
        appearance = prepare_appearance(facts)
        verbal = prepare_verbal(facts)
        self.assertIn("appearance_dress_2", appearance["prompt"])
        self.assertIn("verbal_clarity_accuracy_speed_8", verbal["prompt"])
        self.assertTrue(Path(appearance["inputs"]["units"][0]["video"]).is_absolute())
        self.assertTrue(Path(verbal["inputs"]["units"][0]["audio"]).is_absolute())

    def test_agent7_does_not_invent_board_score(self) -> None:
        prompt = agent7_implementation.build_prompt({})
        self.assertNotIn('"modality": "board_visual"', prompt)
        result, usage = agent7_implementation.score([{"id": 1, "status": "明确支持"}])
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["score"])
        self.assertEqual(usage["calls"], 0)
        with patch.object(agent7_implementation, "call_deepseek_json", return_value=({"text_evidence": [
            {"id": 1, "status": "明确支持"},
            {"id": 11, "status": "明确支持"},
        ]}, {})):
            extracted, _ = agent7_implementation.extract({})
        self.assertEqual([item["id"] for item in extracted["text_evidence"]], sorted(agent7_implementation.TEXT_IDS))
        self.assertTrue(all(item["status"] == "无法判断" for item in extracted["board_evidence"]))

    def test_agent7_input_excludes_speech_metrics_without_changing_agent8(self) -> None:
        facts = {
            "teaching_stage": {"start": 0, "end": 10},
            "teaching_units": {"items": [{"unit_id": "unit_001", "start": 0, "end": 10}]},
            "events": {"items": [{"event_id": "event_001", "unit_id": "unit_001",
                                  "type": "question", "start": 0, "end": 10,
                                  "transcript_item_indices": [1]}]},
            "transcript": {"items": [{"index": 1, "start": 1, "text": "请根据材料分析原因。"}]},
            "measurements": {
                "speech": {"characters_per_minute": 321.7, "filler_count": 83},
                "teaching": {"question_count": 17, "question_wait_ge_3s": 9,
                             "unit_measurements": [{"unit_id": "unit_001", "filler_count": 83}]},
            },
        }
        agent7_prompt = agent7_implementation.build_prompt(facts)
        agent8_prompt = agent8_evaluation.build_prompt(facts)
        self.assertIn("请根据材料分析原因。", agent7_prompt)
        self.assertIn('"start": 0', agent7_prompt)
        self.assertNotIn("总字符速率：", agent7_prompt)
        self.assertNotIn("321.7", agent7_prompt)
        self.assertNotIn('"unit_measurements"', agent7_prompt)
        self.assertIn("321.7", agent8_prompt)

    def test_agent7_uses_qwen_only_for_board_and_deepseek_for_scoring(self) -> None:
        facts, c1 = c1_case()
        facts.update({
            "_asset_root": str(Path.cwd()),
            "teaching_units": {"items": [{
                "unit_id": "unit_001", "assets": {"frames": [{"path": "board.jpg", "timestamp": 12.0}]},
            }]},
        })
        board_answer = {"board_evidence": [
            {"id": 11, "status": "明确支持", "visible_evidence": ["可见板书结构"]},
            {"id": 12, "status": "部分支持", "visible_evidence": ["字迹可辨"]},
        ]}
        text_answer = {"text_evidence": [
            {"id": item_id, "status": "部分支持", "fact_evidence": ["有转写证据"]}
            for item_id in (1, 4, 8, 13)
        ]}
        with patch.object(agent7_implementation, "select_board_images", return_value=[
                 {"path": "board.jpg", "unit_id": "unit_001", "timestamp": 12.0}
             ]), \
             patch.object(agent7_implementation, "file_as_data_url", return_value="data:image/jpeg;base64,AA=="), \
             patch.object(agent7_implementation, "call_deepseek_json", return_value=(text_answer, {})) as deepseek, \
             patch.object(agent7_implementation, "assess_c1", return_value=(c1, {})), \
             patch.object(agent7_implementation, "call_qwen_json", return_value=(board_answer, {})) as qwen, \
             patch.object(agent7_implementation, "score_module", return_value=({"score": 25.0}, {})) as scorer:
            extracted, _ = agent7_implementation.extract(facts)
            scored, _ = agent7_implementation.score(extracted, facts=facts)
        self.assertEqual(scored["score"], 25.0)
        self.assertEqual(deepseek.call_count, 1)
        self.assertEqual(qwen.call_count, 1)
        self.assertEqual(scorer.call_count, 1)
        self.assertEqual(len(extracted["board_images"]), 1)

    def test_agent7_scoring_receives_board_evidence_and_sums_five_dimensions(self) -> None:
        rows, model_result = self._valid_agent7_scoring_case()
        facts, c1 = c1_case()
        with patch("scoring.agent_scorer.call_json", return_value=(model_result, {})) as deepseek:
            scored, _ = agent7_implementation.score(
                {"evidence": rows, "c1": c1}, facts=facts,
            )
        self.assertEqual(scored["score"], 24.0)
        self.assertEqual(scored["dimension_scores"]["board"], 5.0)
        self.assertEqual(scored["dimensions"][0]["band"],
                         load_rubric("teaching_implementation")["scoring"]["dimensions"][0]["levels"][2]["description"])
        prompt = deepseek.call_args.args[1]
        self.assertIn('"source": "board_visual"', prompt)
        self.assertIn('"start": 10', prompt)

    def test_agent7_rejects_inconsistent_anchor_range(self) -> None:
        rows, model_result = self._valid_agent7_scoring_case()
        model_result["dimensions"][0]["score_range"] = [5, 6]
        _, c1 = c1_case()
        with patch("scoring.agent_scorer.call_json", return_value=(model_result, {})):
            with self.assertRaisesRegex(ValueError, "声明的区间与分数不一致"):
                agent7_implementation.score({"evidence": rows, "c1": c1})

    def test_agent7_rejects_cross_dimension_evidence(self) -> None:
        rows, model_result = self._valid_agent7_scoring_case()
        model_result["dimensions"][0]["supporting_evidence_ids"] = [4]
        _, c1 = c1_case()
        with patch("scoring.agent_scorer.call_json", return_value=(model_result, {})):
            with self.assertRaisesRegex(ValueError, "跨维"):
                agent7_implementation.score({"evidence": rows, "c1": c1})

    def test_agent6_total_is_calculated_from_rubric_elements(self) -> None:
        result = {"element_assessment": {
            "content_alignment": {"score": 3.1},
            "objectives_difficulties": {"score": 2.4},
            "student_method": {"score": 2.4},
        }, "score": 10, "level": "优档"}
        with patch.object(agent6_design, "call_json", return_value=(result, {})):
            scored, _ = agent6_design.score({"evidence_items": []})
        self.assertEqual(scored["score"], 7.9)
        self.assertEqual(scored["level"], "中档")

    def test_agent6_v27_prompt_filters_only_external_absence_risks(self) -> None:
        evidence = {"evidence_items": [{
            "id": 1, "missing_or_risk": ["未提供课程标准", "核心内容衔接较弱"],
        }]}
        prompt = agent6_design.build_score_prompt(evidence)
        self.assertIn("不要先定总档，也不要预设基础分", prompt)
        self.assertIn("核心内容衔接较弱", prompt)
        self.assertNotIn("未提供课程标准", prompt)
        self.assertEqual(evidence["evidence_items"][0]["missing_or_risk"][0], "未提供课程标准")
        self.assertIn("重点看：主题、教材核心", agent6_design.build_evidence_prompt({"lesson_plan": {"cleaned_text": "教案正文"}}))

    def test_agent6_never_sends_raw_examiner_score_to_model(self) -> None:
        facts = {"lesson_plan": {
            "cleaned_text": "教案正文", "raw_ocr_text": "考官等第：优；教案正文",
            "pages": [{"raw_text": "考官等第：优"}],
        }}
        prompt = agent6_design.build_evidence_prompt(facts)
        self.assertIn("教案正文", prompt)
        self.assertNotIn("考官等第：优", prompt)
        with self.assertRaisesRegex(ValueError, "已清洗的教案 OCR"):
            agent6_design.extract({"lesson_plan": {"raw_ocr_text": "考官等第：优"}})
        state = {"facts": {"lesson_plan": {"raw_ocr_text": "考官等第：优"}}, "options": {"score_design": True}}
        output = _design_node(state)
        self.assertEqual(output["agent_outputs"]["teaching_design"]["status"], "incomplete")

    def test_agent8_band_comes_from_json(self) -> None:
        result = {
            "process_evaluation": {"score": 3.0, "band": "wrong", "evidence": []},
            "effect_evaluation": {"score": 4.2, "band": "wrong", "evidence": []},
        }
        with patch.object(agent8_evaluation, "call_json", return_value=(result, {})):
            scored, _ = agent8_evaluation.evaluate({})
        self.assertEqual(scored["process_evaluation"]["band"], "2.5-3.9")
        self.assertEqual(scored["effect_evaluation"]["band"], "4.0-5.0")

    def test_failed_multimodal_observation_cannot_be_scored(self) -> None:
        with self.assertRaisesRegex(ValueError, "观察失败"):
            score_module("verbal", [{"unit_id": "unit_001", "observation": {"status": "error"}}])

    def test_unstructured_multimodal_observation_cannot_be_scored(self) -> None:
        for module in ("appearance", "verbal"):
            with self.subTest(module=module), self.assertRaisesRegex(ValueError, "缺少可核查的结构化观察"):
                score_module(module, [{"unit_id": "unit_001", "observation": {"note": "观察已完成"}}])

    def test_graph_marks_missing_board_and_qwen_failures_incomplete(self) -> None:
        with patch("agents.agent7_implementation.extract", return_value=({"evidence": [{"evidence_id": 1, "status": "positive"}]}, {})):
            implementation = _implementation_node({"facts": {}, "options": {"score_teaching": True}})
        self.assertEqual(implementation["agent_outputs"]["teaching_implementation"]["status"], "incomplete")
        with patch("agents.agent4_verbal.extract", return_value=([{"unit_id": "unit_001", "observation": {"status": "error"}}], {})):
            verbal = _verbal_node({"facts": {}, "options": {"score_multimodal": True}})
        self.assertEqual(verbal["agent_outputs"]["verbal"]["status"], "incomplete")

    def test_workflow_does_not_report_partial_total_as_complete(self) -> None:
        evaluation_result = {
            "process_evaluation": {"score": 3.0, "evidence": []},
            "effect_evaluation": {"score": 3.0, "evidence": []},
        }
        with patch("agents.agent7_implementation.extract", return_value=({"evidence": []}, {})), \
             patch("agents.agent8_evaluation.evaluate", return_value=(evaluation_result, {})):
            report = run_candidate_workflow(
                "test", {}, Path(".env"), score_teaching=True, score_multimodal=False,
            )
        self.assertEqual(report["status"], "incomplete")
        self.assertIsNone(report["summary"]["total_score"])
        self.assertEqual(report["agents"]["agent8"]["score"]["value"], 6.0)

    def test_extract_only_flags_enable_the_requested_agents(self) -> None:
        with patch("agents.agent7_implementation.extract", return_value=({"evidence": []}, {})) as agent7, \
             patch("agents.agent8_evaluation.extract", return_value=({"evidence": []}, {})) as agent8:
            report = run_candidate_workflow(
                "test", {}, Path(".env"), score_teaching=False, score_multimodal=False,
                extract_teaching=True,
            )
        self.assertEqual(agent7.call_count, 1)
        self.assertEqual(agent8.call_count, 1)
        self.assertEqual(report["status"], "evidence_only")

    def test_pipeline_runs_formal_segmentation_before_audio_and_agents(self) -> None:
        with patch.object(run_pipeline, "run_step") as run_step, \
             patch("sys.argv", ["run_pipeline.py", "--candidate-id", "example", "--skip-evaluation"]):
            run_pipeline.main()
        commands = [call.args[0] for call in run_step.call_args_list]
        self.assertEqual([Path(commands[0][1]).name, *[command[3] for command in commands[1:]]], [
            "run_preprocessing.py", "semantic-segmentation", "event-quality", "audio",
        ])
        self.assertTrue(all(command[1:3] == ["-m", "preprocessing.commands"] for command in commands[1:]))

    def test_pipeline_subprocess_can_import_modules_from_other_working_directories(self) -> None:
        with patch.object(run_pipeline.subprocess, "run") as subprocess_run:
            run_pipeline.run_step(["python", "-m", "preprocessing.commands", "audio"], "audio")
        call = subprocess_run.call_args
        self.assertTrue(call.kwargs["check"])
        self.assertIn(str(Path(run_pipeline.__file__).resolve().parent), call.kwargs["env"]["PYTHONPATH"].split(run_pipeline.os.pathsep))


if __name__ == "__main__":
    unittest.main()
