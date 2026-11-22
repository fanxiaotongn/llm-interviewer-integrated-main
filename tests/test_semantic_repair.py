"""The semantic segmenter may omit short acknowledgements, but not teaching content."""

from __future__ import annotations

import unittest

from preprocessing.semantic_segmentation import (
    repair_local_alignment_defects, repair_missing_short_turns, validate_and_materialize,
)


class SemanticRepairTests(unittest.TestCase):
    @staticmethod
    def _case(missing_text: str):
        draft = {"events": [{"transcript_items": [
            {"index": 1, "start": 1.0, "end": 2.0, "text": "讲解"},
            {"index": 2, "start": 2.0, "end": 3.0, "text": missing_text},
            {"index": 3, "start": 3.0, "end": 4.0, "text": "下一段"},
        ]}]}
        parsed = {"events": [
            {"event_type": "lecture_explanation", "item_indices": [1], "start": 1.0, "end": 2.0,
             "unit_id": "unit_001", "unit_title": "讲解"},
            {"event_type": "lecture_explanation", "item_indices": [3], "start": 3.0, "end": 4.0,
             "unit_id": "unit_001", "unit_title": "讲解"},
        ]}
        return draft, parsed

    def test_isolated_acknowledgement_is_repaired_and_recorded(self):
        draft, parsed = self._case("好，")
        repaired = repair_missing_short_turns(parsed, draft)
        formal = validate_and_materialize(repaired, draft)
        self.assertEqual(formal["metadata"]["auto_repaired_item_indices"], [2])
        self.assertEqual(formal["events"][0]["end"], 3.0)
        self.assertEqual(formal["events"][0]["transcript_items"][-1]["text"], "好，")
        self.assertEqual(parsed["events"][0]["item_indices"], [1])

    def test_substantive_missing_text_still_fails(self):
        draft, parsed = self._case("为什么会发生洋务运动？")
        repaired = repair_missing_short_turns(parsed, draft)
        with self.assertRaisesRegex(ValueError, "transcript items not assigned"):
            validate_and_materialize(repaired, draft)

    def test_duplicate_at_event_boundary_keeps_the_temporal_owner(self):
        draft, parsed = self._case("好")
        parsed["events"][0]["item_indices"] = [1, 2]
        parsed["events"][1]["item_indices"] = [2, 3]
        parsed["events"][1]["start"] = 2.0
        repaired = repair_local_alignment_defects(parsed, draft)
        formal = validate_and_materialize(repaired, draft)
        self.assertEqual(formal["metadata"]["auto_repaired_duplicate_indices"], [2])
        self.assertEqual([item["index"] for item in formal["events"][0]["transcript_items"]], [1])
        self.assertEqual([item["index"] for item in formal["events"][1]["transcript_items"]], [2, 3])

    def test_small_model_timing_error_uses_transcript_time(self):
        draft, parsed = self._case("好")
        parsed["events"][1]["start"] = 2.0
        parsed["events"][1]["end"] = 3.0
        parsed["events"][1]["item_indices"] = [2, 3]
        parsed["events"][0]["item_indices"] = [1]
        repaired = repair_local_alignment_defects(parsed, draft)
        formal = validate_and_materialize(repaired, draft)
        self.assertEqual(formal["events"][1]["end"], 4.0)
        self.assertEqual(len(formal["metadata"]["auto_repaired_boundaries"]), 1)

    def test_large_model_timing_error_is_not_auto_repaired(self):
        draft, parsed = self._case("好")
        parsed["events"][0]["start"] = -30.0
        self.assertIs(repair_local_alignment_defects(parsed, draft), parsed)


if __name__ == "__main__":
    unittest.main()
