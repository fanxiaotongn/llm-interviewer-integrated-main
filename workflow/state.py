"""项目内部稳定的数据契约。

真实数据集的文件命名和字段变化应由适配层吸收，后续流程只使用这里的对象。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class VideoRecord:
    stage: str
    path: Path | None = None
    transcript_path: Path | None = None
    transcript: str = ""


@dataclass
class ReferenceScores:
    dimensions: dict[str, float] = field(default_factory=dict)
    total: float | None = None


@dataclass
class CandidateRecord:
    candidate_id: str
    root: Path
    videos: dict[str, VideoRecord] = field(default_factory=dict)
    exam_question: str = ""
    lesson_plan: str = ""
    reference_scores: ReferenceScores = field(default_factory=ReferenceScores)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EventAsset:
    event_id: str
    event_type: str
    start: float
    end: float
    title: str = ""
    transcript: str = ""
    video_path: Path | None = None
    audio_path: Path | None = None
    frame_paths: list[Path] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidencePackage:
    agent: str
    candidate_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    timeline_transcript: list[dict[str, Any]] = field(default_factory=list)
    measurements: dict[str, Any] = field(default_factory=dict)
    source_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class AgentResult:
    agent: str
    score: float | None = None
    max_score: float | None = None
    achieved_items: list[str] = field(default_factory=list)
    unachieved_items: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    comment: str = ""
    raw_output: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
