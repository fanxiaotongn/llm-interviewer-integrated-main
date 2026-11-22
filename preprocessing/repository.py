"""文件型数据仓库。

这是当前阶段唯一的数据访问入口。真实数据集到位后，主要修改这里的路径和字段适配。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from workflow.state import CandidateRecord, ReferenceScores, VideoRecord


class CandidateFileRepository:
    def __init__(self, data_root: str | Path):
        self.data_root = Path(data_root)

    def list_candidate_ids(self) -> list[str]:
        if not self.data_root.exists():
            return []
        return sorted(
            p.name
            for p in self.data_root.iterdir()
            if p.is_dir() and ((p / "manifest.json").exists() or (p / "candidate.json").exists())
        )

    def load_candidate(self, candidate_id: str) -> CandidateRecord:
        root = self.data_root / candidate_id
        if not root.is_dir():
            raise FileNotFoundError(f"candidate directory not found: {root}")

        manifest_path = root / "manifest.json"
        metadata = self._load_json(manifest_path)
        if not metadata:
            # 保留未来其他数据格式的适配入口。
            metadata = self._load_json(root / "candidate.json")

        videos: dict[str, VideoRecord] = {}
        media = metadata.get("media", {})
        full_video = media.get("full_video", {})
        if full_video.get("path"):
            videos["full"] = VideoRecord(
                stage="full",
                path=self._resolve(root, full_video["path"]),
                transcript_path=self._resolve(root, full_video.get("transcript", {}).get("path")),
                transcript=self._read_text(self._resolve(root, full_video.get("transcript", {}).get("plain_text_path"))),
            )
        for stage in media.get("stages", []):
            stage_id = str(stage.get("stage_id", stage.get("stage_name", "unknown")))
            transcript = stage.get("transcript", {})
            videos[stage_id] = VideoRecord(
                stage=str(stage.get("stage_name", stage_id)),
                path=self._resolve(root, stage.get("video", {}).get("path")),
                transcript_path=self._resolve(root, transcript.get("path")),
                transcript=self._read_text(self._resolve(root, transcript.get("path"))),
            )

        question = metadata.get("question", {})
        scores = {
            str(row.get("item")): float(row["examiner_score"])
            for row in metadata.get("scores", [])
            if row.get("item") is not None and row.get("examiner_score") is not None
        }
        return CandidateRecord(
            candidate_id=candidate_id,
            root=root,
            videos=videos,
            exam_question=str(question.get("text", "")),
            lesson_plan=str(metadata.get("lesson_plan", {})),
            reference_scores=ReferenceScores(
                dimensions=scores,
                total=float(metadata["total_score"]) if metadata.get("total_score") is not None else None,
            ),
            metadata=metadata,
        )

    @staticmethod
    def _resolve(root: Path, value: str | None) -> Path | None:
        if not value:
            return None
        path = Path(value)
        return path if path.is_absolute() and path.exists() else root / path

    @staticmethod
    def _read_text(path: Path | None) -> str:
        if not path or not path.exists() or path.suffix.lower() != ".txt":
            return ""
        return path.read_text(encoding="utf-8")

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else {}

    @staticmethod
    def write_json(path: str | Path, value: Any) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, default=str)
