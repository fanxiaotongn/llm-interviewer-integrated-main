"""Offline checks for source-time refusals; never call a model service."""

import copy
import json
import subprocess
import unittest
from unittest.mock import Mock, patch

from agents import agent3_appearance as a3, agent4_verbal as a4
from agents.media_clip_time import (
    ClipTimeError, check_clip_duration, clip_time_instruction, has_clip_time_refusal, observe_clip,
)
from scoring.agent_scorer import score_module


UNIT = {"unit_id": "unit_002", "start": 245.83, "end": 364.25,
        "video": "clip.mp4", "audio": "clip.wav", "transcript": [], "measurements": {}}
REFUSED = {"status": "insufficient", "evidence_list": [{
    "observation": "无法观察，提供的视频或关键帧时间范围（245.83-364.25秒）与输入的视频时长（约118秒）不符。",
    "status": "insufficient",
}]}
GOOD = {"evidence_list": [{"dimension_id": "appearance_dress_2",
                           "absolute_time": "255.83 - 265.83", "observation": "衣着整洁"}]}
MATCHED = {"status": "matched", "actual_seconds": 118.51, "expected_seconds": 118.42}


class MediaClipTimeTests(unittest.TestCase):
    def test_both_clocks_are_explained_without_changing_output_clock(self):
        instruction = clip_time_instruction(UNIT)
        for text in ("0秒", "118.42", "245.83", "364.25", "原视频时间＝245.83＋切片内部时间"):
            self.assertIn(text, instruction)
        keyframes = clip_time_instruction(UNIT, keyframes=True)
        self.assertIn("静态图片不能证明", keyframes)
        self.assertNotIn("预计长度", keyframes)

    def test_recognizes_historical_refusals_but_not_real_visibility_limits(self):
        for text in (
            REFUSED["evidence_list"][0]["observation"],
            "无法观察。提供的时间范围（208.86-236.96秒）超出视频时长，画面不可见。",
            "无法观察，提供的视频时间为00:00至00:50，不包含指定的193.18-243.53秒时间段。",
            "无法听取。提供的音频时长与请求的时间范围不匹配。",
        ):
            self.assertTrue(has_clip_time_refusal({"observation": text}), text)
        for text in ("面部被遮挡，无法观察眼神", "音频有噪声，部分字句听不清", "关键帧无法判断持续动作",
                     "教师视频表现自然，没有超过预期的多余动作"):
            self.assertFalse(has_clip_time_refusal({"observation": text}), text)

    def test_valid_observation_never_probes_or_retries(self):
        model = Mock(return_value=(copy.deepcopy(GOOD), {"total_tokens": 10}))
        with patch("agents.media_clip_time.check_clip_duration") as probe:
            result, usage = observe_clip(model, "system", [], None, UNIT, "clip.mp4")
        self.assertEqual(result, GOOD)
        self.assertEqual(usage, {"total_tokens": 10})
        self.assertEqual(model.call_count, 1)
        probe.assert_not_called()

    def test_local_probe_accepts_expected_packet_difference(self):
        completed = subprocess.CompletedProcess([], 0, json.dumps({"format": {"duration": "118.51"}}), "")
        with patch("agents.media_clip_time.Path.is_file", return_value=True), \
             patch("agents.media_clip_time.subprocess.run", return_value=completed):
            check = check_clip_duration("clip.mp4", UNIT)
        self.assertEqual(check["status"], "matched")

    def test_wrong_duration_and_missing_probe_are_not_treated_as_valid(self):
        completed = subprocess.CompletedProcess([], 0, json.dumps({"format": {"duration": "30"}}), "")
        with patch("agents.media_clip_time.Path.is_file", return_value=True), \
             patch("agents.media_clip_time.subprocess.run", return_value=completed):
            self.assertEqual(check_clip_duration("clip.mp4", UNIT)["status"], "mismatch")
        with patch("agents.media_clip_time.Path.is_file", return_value=True), \
             patch("agents.media_clip_time.subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(check_clip_duration("clip.mp4", UNIT)["status"], "unverified")

    def test_one_correction_preserves_rejected_response_and_usage(self):
        content = [{"type": "text", "text": "original"}]
        model = Mock(side_effect=[(copy.deepcopy(REFUSED), {"total_tokens": 10}),
                                  (copy.deepcopy(GOOD), {"total_tokens": 20})])
        with patch("agents.media_clip_time.check_clip_duration", return_value=MATCHED):
            result, usage = observe_clip(model, "system", content, None, UNIT, "clip.mp4")
        self.assertEqual(result, GOOD)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(usage["rejected_observation"], REFUSED)
        self.assertEqual(usage["initial"]["total_tokens"] + usage["clip_time_repair"]["total_tokens"], 30)
        self.assertIn("118.51", model.call_args.args[1][-1]["text"])
        self.assertEqual(content, [{"type": "text", "text": "original"}])

    def test_real_occlusion_on_correction_is_preserved(self):
        occluded = {"status": "insufficient", "evidence_list": [{"observation": "面部遮挡，无法观察眼神"}]}
        model = Mock(side_effect=[(copy.deepcopy(REFUSED), {}), (occluded, {})])
        with patch("agents.media_clip_time.check_clip_duration", return_value=MATCHED):
            result, _ = observe_clip(model, "system", [], None, UNIT, "clip.mp4")
        self.assertEqual(result, occluded)

    def test_persistent_refusal_is_error_after_exactly_two_requests(self):
        model = Mock(return_value=(copy.deepcopy(REFUSED), {}))
        with patch("agents.media_clip_time.check_clip_duration", return_value=MATCHED):
            with self.assertRaises(ClipTimeError) as caught:
                observe_clip(model, "system", [], None, UNIT, "clip.mp4")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(len(caught.exception.responses), 2)

    def test_unverified_clip_does_not_get_another_model_request(self):
        model = Mock(return_value=(copy.deepcopy(REFUSED), {}))
        with patch("agents.media_clip_time.check_clip_duration", return_value={"status": "unverified"}):
            with self.assertRaises(ClipTimeError):
                observe_clip(model, "system", [], None, UNIT, "clip.mp4")
        self.assertEqual(model.call_count, 1)

    def test_agent3_failed_correction_does_not_fall_back_or_enter_scoring(self):
        with patch.object(a3, "prepare", return_value={"prompt": "observe", "inputs": {"units": [UNIT]}}), \
             patch.object(a3, "_media_content", return_value=([{"type": "text", "text": "video"}], "video")) as media, \
             patch.object(a3, "call_json", return_value=(copy.deepcopy(REFUSED), {})) as model, \
             patch("agents.media_clip_time.check_clip_duration", return_value=MATCHED):
            rows, usage = a3.extract({})
        self.assertEqual(usage["calls"], 2)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(media.call_count, 1)
        self.assertEqual(rows[0]["observation"]["status"], "error")
        self.assertEqual(len(rows[0]["observation"]["rejected_observations"]), 2)
        with self.assertRaises(ValueError), patch("scoring.agent_scorer.call_json") as score_model:
            score_module("appearance", rows)
        score_model.assert_not_called()

    def test_agent3_video_failure_fallback_explains_keyframe_scope_and_counts_calls(self):
        with patch.object(a3, "prepare", return_value={"prompt": "observe", "inputs": {"units": [{**UNIT, "frames": ["frame"]}]}}), \
             patch.object(a3, "_media_content", return_value=([{"type": "text", "text": "media"}], "video")), \
             patch.object(a3, "call_json", side_effect=[RuntimeError("video unavailable"), (copy.deepcopy(GOOD), {})]) as model:
            rows, usage = a3.extract({})
        self.assertEqual(usage["calls"], 2)
        self.assertEqual(rows[0]["input_mode"], "keyframes_after_video_error")
        self.assertIn("关键帧", model.call_args.args[1][-1]["text"])
        self.assertIn("原视频位置", model.call_args.args[1][-1]["text"])

    def test_agent4_corrects_audio_refusal_and_keeps_evidence_fields(self):
        good = {"dimension_evidence": [{"dimension_id": "verbal_clarity_accuracy_speed_8", "evidence_items": [
            {"timestamp": "255.83 - 265.83", "observation": "声音清楚", "indicator": "清晰度"}]}]}
        refused = {"status": "insufficient", "reason": "无法听取，提供的音频时长与原视频时间范围不匹配。"}
        with patch.object(a4, "prepare", return_value={"prompt": "listen", "inputs": {"units": [UNIT]}}), \
             patch.object(a4, "call_json", side_effect=[(refused, {}), (copy.deepcopy(good), {})]) as model, \
             patch("agents.media_clip_time.check_clip_duration", return_value=MATCHED):
            rows, usage = a4.extract({})
        self.assertEqual(usage["calls"], 2)
        self.assertEqual(rows[0]["observation"], good)
        self.assertIn("转录和客观指标中的时间也是原视频时间", model.call_args_list[0].args[1][-1]["text"])


if __name__ == "__main__":
    unittest.main()
