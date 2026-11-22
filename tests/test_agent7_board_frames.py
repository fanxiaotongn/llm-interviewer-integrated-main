"""Offline checks for Agent7 board-frame selection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.agent7_legacy import select_board_images
from preprocessing.board_frame_selection import select_board_frames


class BoardFrameSelectionTests(unittest.TestCase):
    def test_latest_unit_quality_order_and_no_duplicate(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            for name in ("early.jpg", "middle.jpg", "late.jpg", "previous.jpg"):
                (root / name).write_bytes(b"fixture")
            units = [
                {"unit_id": "previous", "end": 50, "assets": {"frames": [
                    {"path": "previous.jpg", "timestamp": 45},
                ]}},
                {"unit_id": "last", "end": 100, "assets": {"frames": [
                    {"path": "early.jpg", "timestamp": 60},
                    {"path": "middle.jpg", "timestamp": 75},
                    {"path": "late.jpg", "timestamp": 90},
                ]}},
            ]
            previews = {"early.jpg": b"A" * 4, "middle.jpg": b"Z" * 4,
                        "late.jpg": b"0" * 4, "previous.jpg": b"D" * 4}
            scores = {"early.jpg": 10, "middle.jpg": 30, "late.jpg": 20, "previous.jpg": 50}

            def quality(path: Path):
                return scores[path.name], previews[path.name]

            with patch("preprocessing.board_frame_selection._quality", side_effect=quality):
                images = select_board_frames(units, asset_root=root)
            self.assertEqual([(item["unit_id"], item["timestamp"]) for item in images],
                             [("last", 75), ("last", 90)])

    def test_fallback_when_last_unit_has_no_usable_image(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            (root / "previous.jpg").write_bytes(b"fixture")
            units = [
                {"unit_id": "previous", "end": 50, "assets": {"frames": [
                    {"path": "previous.jpg", "timestamp": 45},
                ]}},
                {"unit_id": "last", "end": 100, "assets": {"frames": [
                    {"path": "missing.jpg", "timestamp": 90},
                ]}},
            ]
            with patch("preprocessing.board_frame_selection._quality", return_value=(20, None)):
                images = select_board_frames(units, asset_root=root)
            self.assertEqual([(item["unit_id"], item["timestamp"]) for item in images],
                             [("previous", 45)])

    def test_formal_agent_uses_the_same_selector(self) -> None:
        marker = [{"path": "board.jpg", "unit_id": "last", "timestamp": 90}]
        facts = {"teaching_units": {"items": [{"unit_id": "last", "end": 100, "assets": {"frames": []}}]}}
        with patch("agents.agent7_legacy.select_board_frames", return_value=marker) as selector:
            self.assertEqual(select_board_images(facts), marker)
        self.assertEqual(selector.call_args.kwargs["limit"], 2)


if __name__ == "__main__":
    unittest.main()
