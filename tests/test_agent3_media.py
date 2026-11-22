"""仪态仪表视频超限时的关键帧回退，不调用 Qwen。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import agent3_appearance


class Agent3MediaTests(unittest.TestCase):
    def test_oversized_video_uses_keyframes_and_marks_input_mode(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            root = Path(temporary)
            video = root / "video.mp4"
            frame = root / "frame.jpg"
            video.write_bytes(b"video-bytes")
            frame.write_bytes(b"frame-bytes")
            unit = {"video": str(video), "frames": [{"path": str(frame)}]}
            with patch.object(agent3_appearance, "MAX_INLINE_VIDEO_CHARS", 65):
                content, mode = agent3_appearance._media_content(unit)
            self.assertEqual(mode, "keyframes_due_to_video_size")
            self.assertEqual([item["type"] for item in content], ["image_url"])

    def test_normal_video_keeps_video_input(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            video = Path(temporary) / "video.mp4"
            video.write_bytes(b"small")
            content, mode = agent3_appearance._media_content({"video": str(video)})
            self.assertEqual(mode, "video")
            self.assertEqual(content[0]["type"], "video_url")


if __name__ == "__main__":
    unittest.main()
