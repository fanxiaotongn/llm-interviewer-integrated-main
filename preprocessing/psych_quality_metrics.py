#!/usr/bin/env python3
"""心理素质维度本地量化评价（性格特征 + 情绪调控）。

与 scoring.teacher_interview_experiment 的 LLM 语义评分不同，本模块把心理素质维度
落成可复现的本地参考指标体系，不调用大模型：

1. 声学物理类：响度均值与波动系数、语速及波动、基频(F0)变异系数、
   停顿频次与时长、应激场景（答辩 vs 结构化）声学变化率。
2. 言语行为类：响应潜伏期、作答有效语音占比、卡顿/重复频次、迟疑语气词占比。
3. 语义内容类：积极/消极词汇占比、自我肯定表述、困境应对导向比值、
   极端偏激表述占比、客观事实与主观评价比例。

每个指标仍可按框架给定的阈值通过分段线性锚点映射为 2.5-4.5 的
本地审计参考分，便于复核阈值和批量比较；但该参考分不再提供给大模型，
也不作为最终评分依据。给大模型使用的是“方向性辅助信号”：方向、置信度、
最多影响幅度、解释依据与使用限制。

示例：

    python -m preprocessing.psych_quality_metrics \
      --transcript inputs/51_57/51_pipeline_output/transcript.xfyun.json \
      --audio inputs/51_57/51.mp4 \
      --segments inputs/51_57/segments.json \
      --output work/51_57_psych_report.json

正式评分请从 scoring.teacher_interview_experiment 启动，由前置大模型直接读取转写
JSON并逐片段识别考生与考官。本脚本独立运行时只读取转写中已有的 role 字段；
若没有 role 字段，依赖考生角色的指标会明确标记为不可用。

依赖（tf 环境已具备）：numpy, scipy, librosa, soundfile, jieba；
音频抽取需要 ffmpeg（PATH 中或 imageio-ffmpeg）。

注意：所有指标均为外显行为标记，只反映与心理特质相关的可观测表现；
报告中的本地分数仅是行为层证据的审计映射，供人工复核指标分布；
不能单独诊断心理状态，也不单独替代最终面试评分。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import librosa
    import soundfile as sf
except ImportError:  # pragma: no cover
    librosa = None
    sf = None

try:
    import jieba

    jieba.setLogLevel(60)
except ImportError:  # pragma: no cover
    jieba = None


STAGE_ORDER = ("structured_qa", "teaching", "defense")
STAGE_LABELS = {
    "structured_qa": "结构化问答",
    "teaching": "试讲",
    "defense": "答辩",
}

# 应激对比：答辩/追问视为压力场景，结构化问答视为常规场景。
STRESS_BASE_STAGE = "structured_qa"
STRESS_TARGET_STAGE = "defense"

FRAME_LENGTH = 1024
HOP_LENGTH = 320
SILENCE_THRESHOLD_DBFS = -45.0
PAUSE_MIN_SECONDS = 0.3
LONG_GAP_SECONDS = 1.5
F0_MIN, F0_MAX = 70.0, 400.0

# ---------------------------------------------------------------------------
# 指标锚点：每个指标按 (阈值, 分值) 升序给出分段线性映射，
# 区间内线性插值，两端外推截断。所有锚点写入报告以便审计和调整。
# ---------------------------------------------------------------------------
ANCHORS: Dict[str, Tuple[Tuple[float, float], ...]] = {
    # 音量波动系数（有效语音帧、线性幅度 std/mean）：越小越稳。
    # 框架原阈值（<10% 高分）按感知响度理想化设定；线性幅度的 CV 实测普遍在
    # 0.3-1.0，故锚点按本批语料（51-53 号）实测分布校准，排序含义不变。
    "volume_cv": ((0.35, 4.5), (0.50, 4.0), (0.70, 3.5), (0.90, 3.0), (1.20, 2.5)),
    # 平均语速（字/秒，按考生分段）：峰值形，适中偏快最好，过慢/过快降分。
    "speech_rate_mean": (
        (1.0, 2.5), (2.0, 3.0), (3.0, 3.5), (3.8, 4.0),
        (4.6, 4.5), (6.0, 3.5), (7.5, 2.5),
    ),
    # 语速波动（分段语速最大差 字/秒）：越小越从容。
    "speech_rate_fluct": ((0.8, 4.5), (1.5, 4.0), (2.5, 3.5), (3.5, 3.0), (5.0, 2.5)),
    # 基频变异系数：峰值形，平淡(过小)与剧烈波动(过大)都降分；锚点按实测校准。
    "f0_cv": ((0.08, 3.0), (0.15, 4.5), (0.25, 4.0), (0.35, 3.0), (0.50, 2.5)),
    # 平均停顿时长（秒）：越短越流畅。
    "pause_mean": ((0.3, 4.5), (0.5, 4.0), (1.0, 3.0), (1.5, 2.5)),
    # 每百字停顿次数：越少越流畅。
    "pause_per_100": ((2.0, 4.5), (5.0, 3.5), (10.0, 3.0), (15.0, 2.5)),
    # 应激场景声学变化率（语速/响度/基频相对变化均值）：越小自控越强。
    # 框架：<10% → 优；10%-20% → 中；>20% → 差。
    "stress_change": ((0.10, 4.5), (0.20, 3.0), (0.30, 2.5)),
    # 响应潜伏期（秒，峰值形）：0.5-1.5 高，2-3 中，>3 低。
    "latency_mean": ((0.5, 4.0), (1.0, 4.5), (1.5, 4.0), (2.5, 3.0), (3.5, 2.5)),
    # 作答有效语音占比：>90% 高；70%-90% 中；<70% 低。
    "effective_ratio": ((0.5, 2.5), (0.7, 3.0), (0.9, 4.5)),
    # 卡顿/重复（次/百字）：<2 优；2-5 中；>5 差。
    "stutter_per_100": ((2.0, 4.5), (5.0, 3.0), (8.0, 2.5)),
    # 迟疑语气词占比：<2% 高；2%-5% 中；>5% 低。
    "filler_ratio": ((0.02, 4.5), (0.05, 3.0), (0.08, 2.5)),
    # 积极词汇占比（正向词 ÷ 实词数）：占比高 → 4 分以上。
    "positive_ratio": ((0.0, 2.5), (0.01, 3.0), (0.02, 3.5), (0.04, 4.5)),
    # 消极词汇占比：越低越好（与积极占比合成“积极正向词汇”指标）。
    "negative_ratio": ((0.005, 4.5), (0.02, 3.0), (0.04, 2.5)),
    # 自我肯定表述（次/百字）。
    "self_affirm_per_100": ((0.15, 2.5), (0.5, 3.5), (1.2, 4.5)),
    # 自我否定表述（次/百字，与自我肯定合成一个指标）。
    "self_deny_per_100": ((0.05, 4.5), (0.3, 3.0), (0.8, 2.5)),
    # 困境应对导向比值（解决导向词 ÷ 困难抱怨词）：>1 高，≈1 中，<1 低。
    "coping_ratio": ((0.5, 2.5), (1.0, 3.5), (1.5, 4.5)),
    # 极端偏激表述（次/句）：越低越客观。
    "extreme_per_sent": ((0.01, 4.5), (0.04, 3.5), (0.10, 2.5)),
    # 事实/主观语句比：峰值形，以事实为依据最好。
    "fact_subjective_ratio": ((0.4, 2.5), (1.0, 3.5), (1.5, 4.5)),
}

# ---------------------------------------------------------------------------
# 语义词表：基于 jieba 分词与正则匹配的近似统计，可按学科和语料继续扩充。
# ---------------------------------------------------------------------------
POSITIVE_WORDS = (
    "积极", "热爱", "喜欢", "相信", "坚持", "成长", "收获", "责任", "耐心",
    "鼓励", "帮助", "乐观", "开朗", "热情", "认真", "进步", "希望", "信心",
    "快乐", "幸福", "温暖", "支持", "理解", "尊重", "信任", "优秀", "出色",
    "成功", "愉快", "努力", "克服", "没问题",
)
NEGATIVE_WORDS = (
    "失败", "放弃", "糟糕", "讨厌", "烦躁", "焦虑", "无奈", "抱怨", "害怕",
    "担心", "消极", "悲观", "冷漠", "厌烦", "疲惫", "崩溃", "逃避", "压力大",
)
SELF_AFFIRM_PATTERN = re.compile(
    r"我(很|比较|挺|相当|一直)?(有信心|有把握|擅长|能够|胜任|自信)|我相信我|我能行|我可以的|没问题"
)
SELF_DENY_PATTERN = re.compile(
    r"我不行|我做不好|没信心|把握不大|不太会|不敢|心里没底"
)
COPING_WORDS = (
    "解决", "克服", "应对", "改进", "调整", "坚持", "尝试", "办法", "制定",
    "计划", "行动", "突破", "提升", "请教", "反思", "总结", "努力", "沟通",
)
COMPLAINT_WORDS = (
    "放弃", "做不到", "没办法", "太难", "受不了", "无奈", "抱怨", "逃避",
    "崩溃",
)
EXTREME_PATTERN = re.compile(
    r"绝对|根本不?|完全不?|肯定不|不可能|必须得|从来没有|从来不会|一定是|全都|所有人"
)
FACT_MARKERS = (
    "根据", "实际", "经验", "例如", "比如", "案例", "数据", "调查", "实习",
    "实践", "曾经", "上次", "课上", "班级", "带过",
)
SUBJECTIVE_MARKERS = (
    "我觉得", "我认为", "我感觉", "可能", "大概", "也许", "估计", "似乎", "好像",
)
HESITATION_WORDS = ("嗯", "呃", "啊", "这个", "那个", "就是", "然后", "怎么说")

# 重复/卡顿的近似检测：相邻重复的 1-4 字词串，如“我我”“这个这个”“就是就是”。
STUTTER_PATTERN = re.compile(r"([\u4e00-\u9fff]{1,4})\1")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", "", text).strip()


def chinese_char_count(text: str) -> int:
    return len(re.findall(r"[\u3400-\u9fff]", text or ""))


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# 转写加载与阶段划分（正式评分的角色由主脚本前置大模型识别）
# ---------------------------------------------------------------------------
@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    role: Optional[str] = None
    stage: Optional[str] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def load_segments(path: Path) -> List[Segment]:
    raw = load_json(path)
    if isinstance(raw, dict):
        raw = raw.get("segments") or raw.get("data") or raw.get("result")
    if not isinstance(raw, list):
        raise ValueError("转写 JSON 必须是数组，或包含 segments/data/result 数组。")
    segments: List[Segment] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item.get("start", item.get("start_time")))
            end = float(item.get("end", item.get("end_time")))
        except (TypeError, ValueError):
            continue
        text = str(item.get("text", item.get("content", ""))).strip()
        if not text or end < start:
            continue
        speaker = item.get("speaker")
        role = item.get("role")
        segments.append(
            Segment(
                start=start,
                end=end,
                text=text,
                speaker=None if speaker is None else str(speaker),
                role=str(role) if role in {"candidate", "interviewer"} else None,
            )
        )
    if not segments:
        raise ValueError("转写 JSON 中没有可用的 start/end/text 片段。")
    return sorted(segments, key=lambda s: (s.start, s.end))


def find_time(segments: List[Segment], patterns: Tuple[str, ...]) -> Optional[float]:
    compiled = [re.compile(p) for p in patterns]
    for segment in segments:
        if any(p.search(segment.text) for p in compiled):
            return segment.start
    return None


def find_last_time(segments: List[Segment], patterns: Tuple[str, ...]) -> Optional[float]:
    compiled = [re.compile(p) for p in patterns]
    found = [s.start for s in segments if any(p.search(s.text) for p in compiled)]
    return max(found) if found else None


def detect_boundaries(segments: List[Segment]) -> Dict[str, Any]:
    """无人工边界 JSON 时，按流程标记语自动估计阶段边界。"""
    first_question = find_time(segments, (r"第一题", r"请听题"))
    structured_start = first_question if first_question is not None else segments[0].start
    teaching_marker = find_time(segments, (r"请进行试讲", r"开始试讲", r"现在开始"))
    defense_marker = find_time(segments, (r"请回答问题", r"回答两个问题", r"回答问题"))
    closing_marker = find_last_time(segments, (r"谢谢老师", r"谢谢考官", r"面试结束"))
    transcript_end = max(s.end for s in segments)
    scored_end = closing_marker if closing_marker is not None else transcript_end

    teaching_start = teaching_marker if teaching_marker is not None else structured_start
    defense_start = defense_marker if defense_marker is not None else scored_end
    teaching_start = max(teaching_start, structured_start)
    defense_start = max(defense_start, teaching_start)
    scored_end = max(scored_end, defense_start)
    return {
        "structured_qa": {"start": structured_start, "end": teaching_start},
        "teaching": {"start": teaching_start, "end": defense_start},
        "defense": {"start": defense_start, "end": scored_end},
        "excluded_after": scored_end,
        "source": "auto_detect",
        "detection_notes": [
            "未提供 segments.json，阶段边界由转写中的流程标记自动估计，建议人工复核。",
            "面试结束后的语音被排除，避免考官复盘污染指标。",
        ],
    }


def apply_segments_file(
    detected: Dict[str, Any], path: Optional[Path]
) -> Dict[str, Any]:
    if path is None:
        detected.setdefault("source", "auto_detect")
        return detected
    raw = load_json(path)
    rows = raw.get("segments") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        raise ValueError("segments JSON 必须包含顶层 segments 数组。")
    aliases = {
        "structured_qa": "structured_qa",
        "part1_structured_qa": "structured_qa",
        "teaching": "teaching",
        "teaching_demo": "teaching",
        "part2_teaching_demo": "teaching",
        "defense": "defense",
        "defense_qa": "defense",
        "part3_defense_qa": "defense",
    }
    mapped: Dict[str, Dict[str, float]] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        raw_name = str(item.get("name") or item.get("stage_name") or "").strip()
        stage = aliases.get(raw_name)
        if stage is None:
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"segments JSON 中 {raw_name} 的 start/end 无效。") from error
        if end <= start:
            raise ValueError(f"segments JSON 中 {raw_name} 的 end 必须大于 start。")
        mapped[stage] = {"start": start, "end": end}
    missing = [stage for stage in STAGE_ORDER if stage not in mapped]
    if missing:
        raise ValueError("segments JSON 缺少必要阶段：" + ", ".join(missing))
    if mapped["structured_qa"]["end"] > mapped["teaching"]["start"]:
        raise ValueError("segments JSON 中结构化问答与试讲时间重叠。")
    if mapped["teaching"]["end"] > mapped["defense"]["start"]:
        raise ValueError("segments JSON 中试讲与答辩时间重叠。")
    for stage in STAGE_ORDER:
        detected[stage] = mapped[stage]
    detected["excluded_after"] = mapped["defense"]["end"]
    detected["source"] = "segments_json"
    detected["segments_source"] = str(path)
    detected.setdefault("detection_notes", []).append(
        "阶段边界直接使用 pipeline segments.json。"
    )
    return detected


def assign_stages(segments: List[Segment], boundaries: Dict[str, Any]) -> None:
    for segment in segments:
        segment.stage = None
        if segment.start >= boundaries["excluded_after"]:
            segment.stage = "excluded"
            continue
        for stage in STAGE_ORDER:
            interval = boundaries[stage]
            if segment.end >= interval["start"] and segment.start < interval["end"]:
                segment.stage = stage
                break
        if segment.stage is None:
            segment.stage = "preamble"


def stage_segments(
    segments: List[Segment], stage: str, role: Optional[str] = None
) -> List[Segment]:
    return [
        s for s in segments
        if s.stage == stage and (role is None or s.role == role)
    ]


# ---------------------------------------------------------------------------
# 音频抽取与帧级特征
# ---------------------------------------------------------------------------
def resolve_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError(
            "需要 ffmpeg 才能抽取音频；请安装 ffmpeg 或 pip install imageio-ffmpeg。"
        )


def extract_audio_to_wav(media_path: Path, duration: float, output_path: Path) -> None:
    command = [
        resolve_ffmpeg(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 音频抽取失败：{result.stderr[-500:]}")


@dataclass
class AudioFrames:
    """帧级音频特征与各阶段/考生时间窗掩码。"""

    sr: int
    duration: float
    rms_linear: np.ndarray
    rms_db: np.ndarray
    f0: Optional[np.ndarray]
    frame_times: np.ndarray
    silence_threshold_dbfs: float
    noise_floor_dbfs: Optional[float]
    silence_threshold_method: str
    candidate_mask: Optional[np.ndarray] = None
    candidate_stage_masks: Dict[str, np.ndarray] = field(default_factory=dict)


def clip_windows(
    windows: List[Tuple[float, float]], lo: float, hi: float
) -> List[Tuple[float, float]]:
    result = []
    for start, end in windows:
        start = max(start, lo)
        end = min(end, hi)
        if end > start:
            result.append((start, end))
    return result


def interval_mask(times: np.ndarray, windows: List[Tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(len(times), dtype=bool)
    for start, end in windows:
        mask |= (times >= start) & (times <= end)
    return mask


def adaptive_silence_threshold(
    rms_db: np.ndarray,
    frame_times: np.ndarray,
    excluded_after: float,
) -> Tuple[float, Optional[float], str]:
    """Estimate a per-file silence threshold from the low-energy floor.

    The configured global threshold remains the lower bound, so a quiet, clean
    recording does not become overly sensitive. Noisy recordings get a higher
    threshold, which makes long-silence detection less likely to be masked by
    room noise.
    """
    scored = rms_db[
        (frame_times >= 0.0)
        & (frame_times <= excluded_after)
        & np.isfinite(rms_db)
    ]
    if len(scored) < 20:
        return SILENCE_THRESHOLD_DBFS, None, "fallback_configured_threshold"
    noise_floor = float(np.percentile(scored, 10))
    adaptive = min(-32.0, max(SILENCE_THRESHOLD_DBFS, noise_floor + 6.0))
    return round(float(adaptive), 3), round(noise_floor, 3), "p10_noise_floor_plus_6db"


def compute_audio_frames(
    wav_path: Path,
    segments: List[Segment],
    boundaries: Dict[str, Any],
) -> AudioFrames:
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    n = len(audio)
    if n < FRAME_LENGTH:
        raise ValueError("抽取到的音频过短，无法计算帧级特征。")

    n_frames = 1 + (n - FRAME_LENGTH) // HOP_LENGTH
    rms_linear = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        chunk = audio[i * HOP_LENGTH: i * HOP_LENGTH + FRAME_LENGTH]
        rms_linear[i] = math.sqrt(float(np.mean(chunk * chunk)) + 1e-12)
    rms_db = 20.0 * np.log10(np.maximum(rms_linear, 1e-7))
    frame_times = (np.arange(n_frames) * HOP_LENGTH + FRAME_LENGTH / 2.0) / sr
    excluded_after = float(boundaries["excluded_after"])
    silence_threshold, noise_floor, threshold_method = adaptive_silence_threshold(
        rms_db, frame_times, excluded_after
    )

    f0 = None
    if librosa is not None:
        try:
            f0 = librosa.yin(
                audio,
                fmin=F0_MIN,
                fmax=F0_MAX,
                sr=sr,
                frame_length=FRAME_LENGTH,
                hop_length=HOP_LENGTH,
                center=False,
            ).astype(np.float32)
            if len(f0) != n_frames:
                f0 = None
        except Exception:
            f0 = None

    candidate_windows = [(s.start, s.end) for s in segments if s.role == "candidate"]
    frames = AudioFrames(
        sr=sr,
        duration=n / sr,
        rms_linear=rms_linear,
        rms_db=rms_db,
        f0=f0,
        frame_times=frame_times,
        silence_threshold_dbfs=silence_threshold,
        noise_floor_dbfs=noise_floor,
        silence_threshold_method=threshold_method,
        candidate_mask=interval_mask(
            frame_times, clip_windows(candidate_windows, 0.0, excluded_after)
        ),
    )
    for stage in STAGE_ORDER:
        interval = boundaries[stage]
        stage_windows = clip_windows(
            [(interval["start"], interval["end"])], 0.0, excluded_after
        )
        cand_stage = clip_windows(candidate_windows, interval["start"], interval["end"])
        frames.candidate_stage_masks[stage] = interval_mask(frame_times, cand_stage)
    return frames


def silence_runs_seconds(
    frames: AudioFrames, mask: np.ndarray, pause_min_seconds: float
) -> List[float]:
    """在考生时间窗内按能量阈值找连续静音段时长（秒）。"""
    silent = mask & (frames.rms_db < frames.silence_threshold_dbfs)
    if not silent.any():
        return []
    edges = np.diff(silent.astype(np.int8))
    starts = np.where(edges == 1)[0] + 1
    ends = np.where(edges == -1)[0] + 1
    if silent[0]:
        starts = np.concatenate(([0], starts))
    if silent[-1]:
        ends = np.concatenate((ends, [len(silent)]))
    run_frames = ends - starts
    runs = run_frames * HOP_LENGTH / frames.sr
    return [float(r) for r in runs if r >= pause_min_seconds]


def pause_features(
    segments: List[Segment],
    boundaries: Dict[str, Any],
    frames: Optional[AudioFrames],
) -> Dict[str, Any]:
    """停顿指标：以考生相邻分段之间的间隙为主（ASR 段内静音通常 <0.3s，
    停顿更多体现在段间）；音频帧级静音作为辅助参考。中间隔着考官等其他
    说话人的间隙不计入（那属于问答轮替，不是考生卡顿）。"""
    per_stage: Dict[str, Any] = {}
    gaps: List[float] = []
    for stage in STAGE_ORDER:
        stage_segs = stage_segments(segments, stage)
        ordered = sorted(stage_segs, key=lambda s: (s.start, s.end))
        stage_gaps = []
        for a, b in zip(ordered, ordered[1:]):
            if a.role == "candidate" and b.role == "candidate":
                gap = b.start - a.end
                if gap >= PAUSE_MIN_SECONDS:
                    stage_gaps.append(gap)
        per_stage[stage] = {
            "count": len(stage_gaps),
            "mean_seconds": round(float(np.mean(stage_gaps)), 3) if stage_gaps else 0.0,
            "long_ge_1_5s": sum(1 for g in stage_gaps if g >= LONG_GAP_SECONDS),
        }
        gaps.extend(stage_gaps)

    frame_silence_total = 0.0
    if frames is not None:
        for stage in STAGE_ORDER:
            mask = frames.candidate_stage_masks.get(stage)
            if mask is None or not mask.any():
                continue
            runs = silence_runs_seconds(frames, mask, PAUSE_MIN_SECONDS)
            frame_silence_total += float(np.sum(runs)) if runs else 0.0

    chars = sum(
        chinese_char_count(s.text)
        for s in segments
        if s.role == "candidate" and s.start < boundaries["excluded_after"]
    )
    return {
        "available": True,
        "gap_count": len(gaps),
        "mean_seconds": round(float(np.mean(gaps)), 3) if gaps else 0.0,
        "max_seconds": round(float(np.max(gaps)), 3) if gaps else 0.0,
        "per_100_chars": round(len(gaps) / max(1, chars) * 100.0, 3),
        "chars": chars,
        "per_stage": per_stage,
        "frame_silence_seconds_auxiliary": round(frame_silence_total, 2),
        "note": "停顿以考生相邻分段间隙统计（无其他说话人插入）；帧级静音为辅助参考。",
    }


def frame_stats(frames: AudioFrames, mask: np.ndarray) -> Dict[str, Any]:
    db = frames.rms_db[mask]
    if len(db) == 0:
        return {"available": False, "reason": "时间窗内无音频帧"}
    rms = frames.rms_linear[mask]
    voiced = db > frames.silence_threshold_dbfs
    db_p10 = float(np.percentile(db, 10))
    db_p25 = float(np.percentile(db, 25))
    db_p50 = float(np.percentile(db, 50))
    db_p75 = float(np.percentile(db, 75))
    db_p90 = float(np.percentile(db, 90))
    silence_runs = silence_runs_seconds(frames, mask, PAUSE_MIN_SECONDS)
    stats: Dict[str, Any] = {
        "available": True,
        "frame_count": int(len(db)),
        "rms_db_mean": round(float(np.mean(db)), 3),
        "rms_db_median": round(db_p50, 3),
        "rms_db_p10": round(db_p10, 3),
        "rms_db_p25": round(db_p25, 3),
        "rms_db_p75": round(db_p75, 3),
        "rms_db_p90": round(db_p90, 3),
        "dynamic_range_db_p90_minus_p10": round(db_p90 - db_p10, 3),
        "rms_db_iqr": round(db_p75 - db_p25, 3),
        "silence_threshold_dbfs": frames.silence_threshold_dbfs,
        "noise_floor_dbfs": frames.noise_floor_dbfs,
        "silence_threshold_method": frames.silence_threshold_method,
        "voiced_ratio_by_energy": round(float(np.mean(voiced)), 4),
        "silence_ratio_by_energy": round(float(1.0 - np.mean(voiced)), 4),
        "long_silence_count_ge_0_3s": len(silence_runs),
        "long_silence_seconds_total": round(float(np.sum(silence_runs)), 3)
        if silence_runs else 0.0,
        "max_silence_seconds": round(float(np.max(silence_runs)), 3)
        if silence_runs else 0.0,
    }
    voiced_rms = rms[voiced]
    if len(voiced_rms) >= 10:
        mean_amp = float(np.mean(voiced_rms))
        stats["volume_cv_voiced"] = (
            round(float(np.std(voiced_rms) / mean_amp), 4) if mean_amp > 0 else None
        )
    else:
        stats["volume_cv_voiced"] = None
    if frames.f0 is not None:
        f0 = frames.f0[mask]
        f0_valid = f0[(f0 >= F0_MIN) & (f0 <= F0_MAX) & voiced]
        stats["f0_frame_count"] = int(len(f0_valid))
        if len(f0_valid) >= 20:
            f0_mean = float(np.mean(f0_valid))
            stats["f0_mean_hz"] = round(f0_mean, 2)
            stats["f0_cv"] = round(float(np.std(f0_valid) / f0_mean), 4)
        else:
            stats["f0_mean_hz"] = None
            stats["f0_cv"] = None
    else:
        stats["f0_note"] = "librosa 不可用或帧数未对齐，未计算基频。"
    return stats


# ---------------------------------------------------------------------------
# 文本/时序指标
# ---------------------------------------------------------------------------
def speech_rate_features(segments: List[Segment]) -> Dict[str, Any]:
    rates = []
    for s in segments:
        dur = s.end - s.start
        chars = chinese_char_count(s.text)
        if dur >= 0.8 and chars >= 4:
            rates.append(chars / dur)
    if len(rates) < 2:
        return {"available": False, "reason": "有效分段不足，无法估计语速波动"}
    rates.sort()
    return {
        "available": True,
        "segment_count": len(rates),
        "mean_rate_cps": round(float(np.mean(rates)), 3),
        "min_rate_cps": round(rates[0], 3),
        "max_rate_cps": round(rates[-1], 3),
        "fluctuation_cps": round(rates[-1] - rates[0], 3),
    }


def response_latency_features(segments: List[Segment]) -> Dict[str, Any]:
    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    latencies: List[float] = []
    per_stage: Dict[str, List[float]] = {}
    for index, segment in enumerate(ordered):
        if segment.role != "candidate":
            continue
        previous = ordered[index - 1] if index else None
        if previous is None or previous.role != "interviewer":
            continue
        gap = segment.start - previous.end
        if 0 <= gap <= 60:
            latencies.append(gap)
            per_stage.setdefault(segment.stage or "unknown", []).append(gap)
    if not latencies:
        return {"available": False, "reason": "缺少考官→考生的相邻分段，无法计算响应潜伏期"}
    return {
        "available": True,
        "count": len(latencies),
        "mean_seconds": round(float(np.mean(latencies)), 3),
        "median_seconds": round(float(np.median(latencies)), 3),
        "max_seconds": round(float(np.max(latencies)), 3),
        "per_stage_mean": {
            stage: round(float(np.mean(v)), 3) for stage, v in per_stage.items()
        },
    }


def effective_speech_ratio(
    segments: List[Segment], boundaries: Dict[str, Any]
) -> Dict[str, Any]:
    """作答有效语音占比 = 考生说话时长 ÷（作答窗口时长 − ≥1.5s 的长间隔）。"""
    has_roles = any(s.role == "candidate" for s in segments) and any(
        s.role == "interviewer" for s in segments
    )
    per_stage: Dict[str, Any] = {}
    ratios: List[float] = []
    for stage in STAGE_ORDER:
        interval = boundaries[stage]
        stage_segs = [s for s in segments if s.stage == stage]
        if not stage_segs:
            per_stage[stage] = {"available": False, "reason": "该阶段无分段"}
            continue
        if has_roles:
            window_segs = [
                s for s in stage_segs if s.role in ("candidate", "interviewer")
            ]
        else:
            window_segs = stage_segs
        first_question = next(
            (s for s in window_segs if s.role == "interviewer"), None
        )
        window_start = first_question.end if (has_roles and first_question) else interval["start"]
        last_end = max(
            (s.end for s in window_segs if s.role == "candidate"),
            default=None,
        )
        if last_end is None or last_end - window_start <= 1.0:
            per_stage[stage] = {"available": False, "reason": "该阶段无考生作答窗口"}
            continue
        speech = 0.0
        for s in window_segs:
            if s.role != "candidate":
                continue
            overlap = min(s.end, last_end) - max(s.start, window_start)
            if overlap > 0:
                speech += overlap
        ordered = sorted(window_segs, key=lambda s: (s.start, s.end))
        long_gaps = 0.0
        for prev, cur in zip(ordered, ordered[1:]):
            if cur.start >= window_start and cur.end <= last_end:
                gap = cur.start - prev.end
                if gap >= LONG_GAP_SECONDS:
                    long_gaps += gap
        denom = (last_end - window_start) - long_gaps
        if denom <= 0.5:
            per_stage[stage] = {"available": False, "reason": "作答窗口过短"}
            continue
        ratio = min(1.0, speech / denom)
        ratios.append(ratio)
        per_stage[stage] = {
            "available": True,
            "window_seconds": round(last_end - window_start, 2),
            "long_gap_seconds": round(long_gaps, 2),
            "speech_seconds": round(speech, 2),
            "ratio": round(ratio, 4),
            "role_resolved": has_roles,
        }
    if not ratios:
        return {"available": False, "reason": "无可用作答窗口"}
    return {
        "available": True,
        "mean_ratio": round(float(np.mean(ratios)), 4),
        "per_stage": per_stage,
    }


def hesitation_and_stutter(segments: List[Segment]) -> Dict[str, Any]:
    """入参应为参与计分的考生文本段（无角色标注时由调用方传入全部计分段）。"""
    text = normalize_text("".join(s.text for s in segments))
    if not text:
        return {"available": False, "reason": "无考生文本"}
    chars = chinese_char_count(text)
    if chars < 50:
        return {"available": False, "reason": "考生文本过短（<50 字），指标不稳定"}

    filler_counts = {w: text.count(w) for w in HESITATION_WORDS}
    filler_total = sum(filler_counts.values())
    if jieba is not None:
        words = [w for w in jieba.cut(text) if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", w)]
        word_total = len(words)
    else:
        word_total = chars
    filler_ratio = filler_total / word_total if word_total else None

    stutters = [m.group(0) for m in STUTTER_PATTERN.finditer(text)]
    stutter_per_100 = len(stutters) / chars * 100.0
    return {
        "available": True,
        "chars": chars,
        "word_total_jieba": word_total,
        "filler_counts": filler_counts,
        "filler_total": filler_total,
        "filler_ratio": round(filler_ratio, 5) if filler_ratio is not None else None,
        "stutter_instances": stutters[:30],
        "stutter_count": len(stutters),
        "stutter_per_100": round(stutter_per_100, 3),
        "note": "卡顿以相邻重复 1-4 字词串近似；口误纠正无法从 ASR 文本可靠识别，未计入。",
    }


def sentence_list(text: str) -> List[str]:
    parts = re.split(r"[。！？!?；;\n]", text)
    return [p for p in (s.strip() for s in parts) if len(p) >= 4]


def semantic_features(segments: List[Segment]) -> Dict[str, Any]:
    text = normalize_text("".join(s.text for s in segments if s.role == "candidate"))
    if not text:
        return {"available": False, "reason": "无考生文本"}
    chars = chinese_char_count(text)
    if chars < 50:
        return {"available": False, "reason": "考生文本过短（<50 字），语义指标不稳定"}

    if jieba is not None:
        words = [w for w in jieba.cut(text) if re.search(r"[\u4e00-\u9fff]", w)]
    else:
        words = list(text)
    content_total = max(1, len(words))

    pos_counts = {w: text.count(w) for w in POSITIVE_WORDS if text.count(w)}
    neg_counts = {w: text.count(w) for w in NEGATIVE_WORDS if text.count(w)}
    pos_total = sum(pos_counts.values())
    neg_total = sum(neg_counts.values())

    affirm_hits = SELF_AFFIRM_PATTERN.findall(text)
    deny_hits = SELF_DENY_PATTERN.findall(text)
    coping_counts = {w: text.count(w) for w in COPING_WORDS if text.count(w)}
    complaint_counts = {w: text.count(w) for w in COMPLAINT_WORDS if text.count(w)}
    coping_total = sum(coping_counts.values())
    complaint_total = sum(complaint_counts.values())

    sentences = sentence_list(text)
    sent_total = len(sentences)
    extreme_hits = [m.group(0) for m in EXTREME_PATTERN.finditer(text)]
    fact_sents = [s for s in sentences if any(k in s for k in FACT_MARKERS)]
    subj_sents = [s for s in sentences if any(k in s for k in SUBJECTIVE_MARKERS)]

    if subj_sents:
        fs_ratio: Optional[float] = round(len(fact_sents) / len(subj_sents), 3)
    elif fact_sents:
        fs_ratio = None  # 主观句为 0，按满分处理
    else:
        fs_ratio = None  # 两者均为 0，不可用

    return {
        "available": True,
        "chars": chars,
        "content_word_total": content_total,
        "sentence_total": sent_total,
        "positive": {
            "counts": pos_counts,
            "total": pos_total,
            "ratio": round(pos_total / content_total, 5),
        },
        "negative": {
            "counts": neg_counts,
            "total": neg_total,
            "ratio": round(neg_total / content_total, 5),
        },
        "self_affirm": {
            "hits": affirm_hits[:20],
            "total": len(affirm_hits),
            "per_100_chars": round(len(affirm_hits) / chars * 100.0, 3),
        },
        "self_deny": {
            "hits": deny_hits[:20],
            "total": len(deny_hits),
            "per_100_chars": round(len(deny_hits) / chars * 100.0, 3),
        },
        "coping": {"counts": coping_counts, "total": coping_total},
        "complaint": {"counts": complaint_counts, "total": complaint_total},
        "extreme": {
            "hits": extreme_hits[:20],
            "total": len(extreme_hits),
            "per_sentence": round(len(extreme_hits) / max(1, sent_total), 4),
        },
        "fact_vs_subjective": {
            "fact_sentence_count": len(fact_sents),
            "subjective_sentence_count": len(subj_sents),
            "fact_examples": fact_sents[:5],
            "subjective_examples": subj_sents[:5],
            "ratio": fs_ratio,
        },
        "note": "词表/正则近似匹配，未做语境消歧；比率分母为 jieba 实词数或句子数。",
    }


def stress_change_rate(
    frames: Optional[AudioFrames],
    segments: List[Segment],
    boundaries: Dict[str, Any],
) -> Dict[str, Any]:
    """答辩（压力场景）相对结构化问答（常规场景）的语速/响度/基频变化率。"""
    base_stage, target_stage = STRESS_BASE_STAGE, STRESS_TARGET_STAGE
    base_segs = stage_segments(segments, base_stage, "candidate")
    target_segs = stage_segments(segments, target_stage, "candidate")
    if not base_segs or not target_segs:
        return {"available": False, "reason": "缺少结构化问答或答辩的考生分段"}

    def stage_rate(segs: List[Segment]) -> Optional[float]:
        chars = sum(chinese_char_count(s.text) for s in segs)
        dur = sum(s.duration for s in segs)
        return chars / dur if dur > 1.0 else None

    base_rate = stage_rate(base_segs)
    target_rate = stage_rate(target_segs)
    changes: Dict[str, Any] = {}
    values: List[float] = []

    if base_rate and target_rate:
        rate_change = abs(target_rate - base_rate) / base_rate
        changes["speech_rate_relative_change"] = round(rate_change, 4)
        values.append(rate_change)

    if frames is not None:
        empty_mask = np.zeros(len(frames.frame_times), dtype=bool)
        base_stats = frame_stats(frames, frames.candidate_stage_masks.get(base_stage, empty_mask))
        target_stats = frame_stats(frames, frames.candidate_stage_masks.get(target_stage, empty_mask))
        if base_stats.get("available") and target_stats.get("available"):
            base_db = base_stats.get("rms_db_mean")
            target_db = target_stats.get("rms_db_mean")
            if base_db is not None and target_db is not None:
                base_amp = 10 ** (base_db / 20.0)
                target_amp = 10 ** (target_db / 20.0)
                vol_change = abs(target_amp - base_amp) / max(base_amp, 1e-9)
                changes["volume_relative_change"] = round(vol_change, 4)
                values.append(vol_change)
            base_f0 = base_stats.get("f0_mean_hz")
            target_f0 = target_stats.get("f0_mean_hz")
            if base_f0 and target_f0:
                f0_change = abs(target_f0 - base_f0) / base_f0
                changes["f0_relative_change"] = round(f0_change, 4)
                values.append(f0_change)
            else:
                changes["f0_note"] = "基频有效帧不足，未纳入应激变化率。"
    else:
        changes["audio_note"] = "音频不可用，仅用转写语速变化率。"

    if not values:
        return {"available": False, "reason": "无可计算的变化分量"}
    return {
        "available": True,
        "components": changes,
        "mean_change_rate": round(float(np.mean(values)), 4),
        "note": "以结构化问答为常规场景、答辩为应激场景的近似；未区分追问强度。",
    }


# ---------------------------------------------------------------------------
# 锚点映射与指标定义
# ---------------------------------------------------------------------------
def band_score(
    value: Optional[float], anchors: Tuple[Tuple[float, float], ...]
) -> Optional[float]:
    if value is None:
        return None
    if value <= anchors[0][0]:
        return anchors[0][1]
    if value >= anchors[-1][0]:
        return anchors[-1][1]
    for (v0, s0), (v1, s1) in zip(anchors, anchors[1:]):
        if v0 <= value <= v1:
            if v1 == v0:
                return s1
            t = (value - v0) / (v1 - v0)
            return round(s0 + t * (s1 - s0), 2)
    return anchors[-1][1]


@dataclass
class IndicatorResult:
    key: str
    name: str
    elements: Tuple[str, ...]
    layer: str
    available: bool
    value: Optional[float] = None
    score: Optional[float] = None
    detail: Dict[str, Any] = field(default_factory=dict)
    reason: Optional[str] = None


def make_indicator(
    key: str,
    name: str,
    elements: Tuple[str, ...],
    layer: str,
    value: Optional[float],
    detail: Dict[str, Any],
    reason: Optional[str] = None,
) -> IndicatorResult:
    if value is None:
        return IndicatorResult(
            key=key,
            name=name,
            elements=elements,
            layer=layer,
            available=False,
            detail=detail,
            reason=reason or detail.get("reason") or "数值不可用",
        )
    return IndicatorResult(
        key=key,
        name=name,
        elements=elements,
        layer=layer,
        available=True,
        value=round(float(value), 5),
        score=band_score(float(value), ANCHORS[key]),
        detail=detail,
    )


def unavailable_indicator(
    key: str, name: str, elements: Tuple[str, ...], layer: str, reason: str
) -> IndicatorResult:
    return IndicatorResult(
        key=key,
        name=name,
        elements=elements,
        layer=layer,
        available=False,
        reason=reason,
    )


def build_indicators(
    segments: List[Segment],
    boundaries: Dict[str, Any],
    frames: Optional[AudioFrames],
) -> List[IndicatorResult]:
    indicators: List[IndicatorResult] = []
    candidate_all = [s for s in segments if s.role == "candidate"]
    scored = [s for s in candidate_all if s.start < boundaries["excluded_after"]]

    # ---------------- 声学物理类 ----------------
    if frames is not None:
        overall_stats = frame_stats(frames, frames.candidate_mask)
        indicators.append(
            make_indicator(
                "volume_cv",
                "音量波动系数（有效语音帧）",
                ("personality", "emotion"),
                "acoustic",
                overall_stats.get("volume_cv_voiced"),
                overall_stats,
                "有效语音帧不足，音量波动系数不可用",
            )
        )
        indicators.append(
            make_indicator(
                "f0_cv",
                "基频(F0)变异系数",
                ("personality", "emotion"),
                "acoustic",
                overall_stats.get("f0_cv"),
                overall_stats,
                "基频有效帧不足或 librosa 不可用",
            )
        )

        # 停顿：考生相邻分段间隙为主，帧级静音为辅，复合为平均时长 + 每百字次数两个子分。
        pause = pause_features(segments, boundaries, frames)
        s_dur = band_score(pause["mean_seconds"], ANCHORS["pause_mean"])
        s_cnt = band_score(pause["per_100_chars"], ANCHORS["pause_per_100"])
        composite = round((s_dur + s_cnt) / 2.0, 2) if s_dur is not None and s_cnt is not None else None
        indicators.append(
            IndicatorResult(
                key="pause_mean",
                name="停顿（平均时长+每百字次数，复合）",
                elements=("personality", "emotion"),
                layer="acoustic",
                available=composite is not None,
                value=pause["mean_seconds"],
                score=composite,
                detail=pause,
            )
        )

        stress = stress_change_rate(frames, segments, boundaries)
        indicators.append(
            IndicatorResult(
                key="stress_change",
                name="应激场景声学变化率",
                elements=("emotion",),
                layer="acoustic",
                available=bool(stress.get("available")),
                value=stress.get("mean_change_rate") if stress.get("available") else None,
                score=band_score(stress.get("mean_change_rate"), ANCHORS["stress_change"])
                if stress.get("available")
                else None,
                detail=stress,
                reason=stress.get("reason"),
            )
        )
    else:
        for key, name in (
            ("volume_cv", "音量波动系数（有效语音帧）"),
            ("f0_cv", "基频(F0)变异系数"),
            ("pause_mean", "停顿（平均时长+每百字次数，复合）"),
        ):
            indicators.append(
                unavailable_indicator(
                    key, name, ("personality", "emotion"), "acoustic",
                    "音频不可用，声学指标未计算",
                )
            )
        indicators.append(
            unavailable_indicator(
                "stress_change", "应激场景声学变化率", ("emotion",), "acoustic",
                "音频不可用，声学指标未计算",
            )
        )

    # 语速（来自转写分段时长，作为声学层的转写近似）
    rate = speech_rate_features(scored)
    if rate.get("available"):
        indicators.append(
            make_indicator(
                "speech_rate_mean",
                "平均语速",
                ("personality",),
                "acoustic",
                rate["mean_rate_cps"],
                rate,
            )
        )
        indicators.append(
            make_indicator(
                "speech_rate_fluct",
                "语速波动幅度",
                ("personality", "emotion"),
                "acoustic",
                rate["fluctuation_cps"],
                rate,
            )
        )
    else:
        indicators.append(
            unavailable_indicator(
                "speech_rate_mean", "平均语速", ("personality",), "acoustic",
                rate.get("reason", "语速不可用"),
            )
        )
        indicators.append(
            unavailable_indicator(
                "speech_rate_fluct", "语速波动幅度", ("personality", "emotion"), "acoustic",
                rate.get("reason", "语速不可用"),
            )
        )

    # ---------------- 言语行为类 ----------------
    scored_all = [s for s in segments if s.start < boundaries["excluded_after"]]
    latency = response_latency_features(scored_all)
    indicators.append(
        IndicatorResult(
            key="latency_mean",
            name="响应潜伏期(均值)",
            elements=("personality", "emotion"),
            layer="behavior",
            available=bool(latency.get("available")),
            value=latency.get("mean_seconds") if latency.get("available") else None,
            score=band_score(latency.get("mean_seconds"), ANCHORS["latency_mean"])
            if latency.get("available")
            else None,
            detail=latency,
            reason=latency.get("reason"),
        )
    )

    effective = effective_speech_ratio(segments, boundaries)
    indicators.append(
        IndicatorResult(
            key="effective_ratio",
            name="作答有效语音占比",
            elements=("personality", "emotion"),
            layer="behavior",
            available=bool(effective.get("available")),
            value=effective.get("mean_ratio") if effective.get("available") else None,
            score=band_score(effective.get("mean_ratio"), ANCHORS["effective_ratio"])
            if effective.get("available")
            else None,
            detail=effective,
            reason=effective.get("reason"),
        )
    )

    hesitation = hesitation_and_stutter(scored)
    if hesitation.get("available"):
        indicators.append(
            make_indicator(
                "stutter_per_100",
                "卡顿/重复频次(次/百字)",
                ("personality", "emotion"),
                "behavior",
                hesitation["stutter_per_100"],
                hesitation,
            )
        )
        indicators.append(
            make_indicator(
                "filler_ratio",
                "迟疑语气词占比",
                ("personality", "emotion"),
                "behavior",
                hesitation["filler_ratio"],
                hesitation,
            )
        )
    else:
        indicators.append(
            unavailable_indicator(
                "stutter_per_100", "卡顿/重复频次", ("personality", "emotion"),
                "behavior", hesitation.get("reason", "文本不可用"),
            )
        )
        indicators.append(
            unavailable_indicator(
                "filler_ratio", "迟疑语气词占比", ("personality", "emotion"),
                "behavior", hesitation.get("reason", "文本不可用"),
            )
        )

    # ---------------- 语义内容类 ----------------
    semantic = semantic_features(scored)
    if semantic.get("available"):
        pos_score = band_score(semantic["positive"]["ratio"], ANCHORS["positive_ratio"])
        neg_score = band_score(semantic["negative"]["ratio"], ANCHORS["negative_ratio"])
        pos_neg = [s for s in (pos_score, neg_score) if s is not None]
        indicators.append(
            IndicatorResult(
                key="positive_ratio",
                name="积极/消极词汇占比（合成）",
                elements=("personality",),
                layer="semantic",
                available=True,
                value=semantic["positive"]["ratio"],
                score=round(sum(pos_neg) / len(pos_neg), 2) if pos_neg else None,
                detail={
                    "positive_ratio": semantic["positive"]["ratio"],
                    "negative_ratio": semantic["negative"]["ratio"],
                    "pos_score": pos_score,
                    "neg_score": neg_score,
                    "counts_positive": semantic["positive"]["counts"],
                    "counts_negative": semantic["negative"]["counts"],
                },
            )
        )
        affirm_score = band_score(
            semantic["self_affirm"]["per_100_chars"], ANCHORS["self_affirm_per_100"]
        )
        deny_score = band_score(
            semantic["self_deny"]["per_100_chars"], ANCHORS["self_deny_per_100"]
        )
        affirm_parts = [s for s in (affirm_score, deny_score) if s is not None]
        indicators.append(
            IndicatorResult(
                key="self_affirm_per_100",
                name="自我肯定表述频次（合成）",
                elements=("personality",),
                layer="semantic",
                available=True,
                value=semantic["self_affirm"]["per_100_chars"],
                score=round(sum(affirm_parts) / len(affirm_parts), 2)
                if affirm_parts
                else None,
                detail={
                    "affirm_per_100": semantic["self_affirm"]["per_100_chars"],
                    "deny_per_100": semantic["self_deny"]["per_100_chars"],
                    "affirm_score": affirm_score,
                    "deny_score": deny_score,
                    "affirm_hits": semantic["self_affirm"]["hits"],
                    "deny_hits": semantic["self_deny"]["hits"],
                },
            )
        )
        c_total = semantic["coping"]["total"]
        p_total = semantic["complaint"]["total"]
        if c_total + p_total > 0:
            top_v, top_s = ANCHORS["coping_ratio"][-1]
            if p_total == 0:
                coping_value = top_v + 1.0
                coping_score = top_s
                raw_ratio = "inf"
            else:
                coping_value = c_total / p_total
                coping_score = band_score(coping_value, ANCHORS["coping_ratio"])
                raw_ratio = round(coping_value, 4)
            indicators.append(
                IndicatorResult(
                    key="coping_ratio",
                    name="困境应对导向比值",
                    elements=("personality",),
                    layer="semantic",
                    available=True,
                    value=round(coping_value, 4),
                    score=coping_score,
                    detail={
                        "coping_counts": semantic["coping"]["counts"],
                        "complaint_counts": semantic["complaint"]["counts"],
                        "raw_ratio": raw_ratio,
                    },
                )
            )
        else:
            indicators.append(
                unavailable_indicator(
                    "coping_ratio", "困境应对导向比值", ("personality",), "semantic",
                    "未出现应对类或困难抱怨类词汇，无法计算比值",
                )
            )
        indicators.append(
            make_indicator(
                "extreme_per_sent",
                "极端偏激表述占比(次/句)",
                ("emotion",),
                "semantic",
                semantic["extreme"]["per_sentence"],
                {
                    "hits": semantic["extreme"]["hits"],
                    "total": semantic["extreme"]["total"],
                    "sentence_total": semantic["sentence_total"],
                },
            )
        )
        raw_ratio = semantic["fact_vs_subjective"]["ratio"]
        top_v, top_s = ANCHORS["fact_subjective_ratio"][-1]
        if raw_ratio is None:
            if semantic["fact_vs_subjective"]["subjective_sentence_count"] == 0 and \
                    semantic["fact_vs_subjective"]["fact_sentence_count"] > 0:
                fact_value = top_v + 1.0
                fact_score = top_s
            else:
                fact_value = None
                fact_score = None
        else:
            fact_value = float(raw_ratio)
            fact_score = band_score(fact_value, ANCHORS["fact_subjective_ratio"])
        indicators.append(
            IndicatorResult(
                key="fact_subjective_ratio",
                name="客观事实与主观评价比例",
                elements=("emotion",),
                layer="semantic",
                available=fact_score is not None,
                value=fact_value,
                score=fact_score,
                detail=semantic["fact_vs_subjective"],
                reason="事实与主观标记语句均为 0，无法计算比例" if fact_score is None else None,
            )
        )
    else:
        for key, name, elements in (
            ("positive_ratio", "积极/消极词汇占比", ("personality",)),
            ("self_affirm_per_100", "自我肯定表述频次", ("personality",)),
            ("coping_ratio", "困境应对导向比值", ("personality",)),
            ("extreme_per_sent", "极端偏激表述占比", ("emotion",)),
            ("fact_subjective_ratio", "客观事实与主观评价比例", ("emotion",)),
        ):
            indicators.append(
                unavailable_indicator(
                    key, name, elements, "semantic",
                    semantic.get("reason", "文本不可用"),
                )
            )

    return indicators


# ---------------------------------------------------------------------------
# 聚合：客观层(声学+言语行为) 60% / 语义层 40%；性格特征 45% / 情绪调控 55%。
# 该聚合结果仅作为历史审计字段保留，不再作为大模型评分输入。
# ---------------------------------------------------------------------------
LAYER_WEIGHTS = {"objective": 0.6, "semantic": 0.4}
ELEMENT_WEIGHTS = {"personality": 0.45, "emotion": 0.55}
ELEMENT_LABELS = {"personality": "性格特征", "emotion": "情绪调控"}

# 客观层指标权重。0 表示保留测量和报告，但不进入本地审计聚合分，
# 也不作为给大模型的核心辅助信号。
OBJECTIVE_INDICATOR_WEIGHTS = {
    "filler_ratio": 1.0,
    "speech_rate_fluct": 0.9,
    "stress_change": 1.0,
    "latency_mean": 0.2,
    "volume_cv": 0.0,
    "f0_cv": 0.0,
    "effective_ratio": 0.2,
    "speech_rate_mean": 0.0,
    "pause_mean": 0.0,
    "stutter_per_100": 0.0,
}
REPORT_ONLY_INDICATOR_NOTE = {
    "volume_cv": "音量波动必须分阶段解释：试讲中的起伏可能来自课堂强调、提问和互动，不作为心理素质扣分；结构化问答和答辩中也只能结合语义、停顿和答辩有效性弱辅助。",
    "f0_cv": "基频/音高波动必须分阶段解释：试讲中的语调变化可能是教学感染力，不作为心理素质扣分；答辩阶段需结合 stress_change 和回答有效性观察。",
    "speech_rate_mean": "平均语速在本批样本中容易给出口语流畅的正向信号，但和心理素质真实分的区分关系弱，暂只报告不计分。",
    "pause_mean": "该停顿复合分在 51-55 样本中分数几乎塌缩，区分度不足，暂只报告不计分。",
    "stutter_per_100": "当前重复/卡顿正则检测过粗，51-55 样本审计映射几乎全为高分，暂只报告不计分。",
}
WEAK_INDICATOR_NOTE = {
    "latency_mean": "响应潜伏期受题目长度、抢答、剪辑和说话人切分影响；短等待不直接代表自信，只作为弱辅助信号。",
    "effective_ratio": "有效语音占比受课堂活动、等待学生回应和 ASR 切分影响，只在明显偏低时有解释价值，弱权重使用。",
}


# 给大模型使用的方向性辅助信号。这里不再把指标换算成 0-5 分，
# 只表达方向、置信度和最多可影响要素分的幅度，避免数字锚定。
AUXILIARY_SIGNAL_RULES: Dict[str, Dict[str, Any]] = {
    "volume_cv": {
        "positive": lambda v: v is not None and v <= 0.50,
        "limiting": lambda v: v is not None and v > 0.70,
        "confidence": "低",
        "max_adjustment": 0.05,
        "basis": "音量稳定性受设备距离和增益影响较大，只能弱辅助。",
    },
    "f0_cv": {
        "positive": lambda v: v is not None and 0.12 <= v <= 0.28,
        "limiting": lambda v: v is not None and (v < 0.08 or v > 0.38),
        "confidence": "低",
        "max_adjustment": 0.05,
        "basis": "基频受性别、嗓音、题材强调和算法误差影响较大。",
    },
    "stress_change": {
        "positive": lambda v: v is not None and v <= 0.12,
        "limiting": lambda v: v is not None and v > 0.22,
        "confidence": "中",
        "max_adjustment": 0.10,
        "basis": "答辩相对结构化问答变化越小，越能弱支持压力场景稳定性。",
    },
    "speech_rate_fluct": {
        "positive": lambda v: v is not None and v <= 1.50,
        "limiting": lambda v: v is not None and v > 3.00,
        "confidence": "中",
        "max_adjustment": 0.10,
        "basis": "语速波动来自 ASR 时间戳，只能辅助观察节奏控制。",
    },
    "latency_mean": {
        "positive": lambda v: v is not None and 0.50 <= v <= 2.50,
        "limiting": lambda v: v is not None and v > 3.50,
        "confidence": "低",
        "max_adjustment": 0.05,
        "basis": "响应等待受题目长度、思考策略和切分误差影响。",
    },
    "effective_ratio": {
        "positive": lambda v: v is not None and v >= 0.85,
        "limiting": lambda v: v is not None and v < 0.70,
        "confidence": "低",
        "max_adjustment": 0.05,
        "basis": "课堂互动和等待学生回应会改变有效语音占比。",
    },
    "filler_ratio": {
        "positive": lambda v: v is not None and v <= 0.02,
        "limiting": lambda v: v is not None and v > 0.05,
        "confidence": "低",
        "max_adjustment": 0.10,
        "basis": "迟疑词能辅助观察语言组织压力，但也可能只是口语习惯。",
    },
}

REPORT_ONLY_SIGNAL_KEYS = {
    "volume_cv",
    "f0_cv",
    "speech_rate_mean",
    "pause_mean",
    "stutter_per_100",
}


def indicator_weight(indicator: IndicatorResult, element: str) -> float:
    if indicator.layer in ("acoustic", "behavior"):
        return float(OBJECTIVE_INDICATOR_WEIGHTS.get(indicator.key, 1.0))
    return 1.0


def indicator_use_policy(indicator: IndicatorResult) -> str:
    if indicator.layer not in ("acoustic", "behavior"):
        return "semantic_scored"
    weight = OBJECTIVE_INDICATOR_WEIGHTS.get(indicator.key, 1.0)
    if weight <= 0:
        return "report_only_not_scored"
    if weight < 0.5:
        return "weak_auxiliary_scored"
    return "auxiliary_scored"


def aggregate(indicators: List[IndicatorResult]) -> Dict[str, Any]:
    elements: Dict[str, Any] = {}
    for element in ("personality", "emotion"):
        layers: Dict[str, Any] = {}
        layer_scores: List[Tuple[float, float]] = []
        for layer_key, layer_weight in LAYER_WEIGHTS.items():
            if layer_key == "objective":
                expected = [
                    i for i in indicators
                    if element in i.elements and i.layer in ("acoustic", "behavior")
                ]
            else:
                expected = [
                    i for i in indicators
                    if element in i.elements and i.layer == layer_key
                ]
            members = [
                i for i in expected
                if i.available and i.score is not None
            ]
            weighted_members = [
                (indicator_weight(i, element), i)
                for i in members
                if indicator_weight(i, element) > 0
            ]
            if weighted_members:
                weight_sum = sum(weight for weight, _ in weighted_members)
                layer_score = round(
                    sum(weight * float(i.score) for weight, i in weighted_members)
                    / weight_sum,
                    3,
                )
            else:
                layer_score = None
            if layer_score is not None:
                layer_scores.append((layer_weight, layer_score))
            layers[layer_key] = {
                "score": layer_score,
                "available_indicator_count": len(members),
                "scored_indicator_count": len(weighted_members),
                "expected_indicator_count": len(expected),
                "indicators": [
                    {
                        "key": i.key,
                        "name": i.name,
                        "value": i.value,
                        "score": i.score,
                        "score_weight": indicator_weight(i, element),
                        "use_policy": indicator_use_policy(i),
                        "available": i.available,
                        "reason": i.reason,
                    }
                    for i in expected
                ],
            }
        if layer_scores:
            weight_total = sum(w for w, _ in layer_scores)
            element_score = round(
                sum(w * s for w, s in layer_scores) / weight_total, 3
            )
            elements[element] = {
                "label": ELEMENT_LABELS[element],
                "weight": ELEMENT_WEIGHTS[element],
                "score": element_score,
                "layers": layers,
                "weight_note": "客观层(声学+言语行为) 60% / 语义层 40%；缺失层权重按可用层归一化。",
            }
        else:
            elements[element] = {
                "label": ELEMENT_LABELS[element],
                "weight": ELEMENT_WEIGHTS[element],
                "score": None,
                "layers": layers,
            }

    scored_elements = [
        (ELEMENT_WEIGHTS[e], elements[e]["score"])
        for e in ("personality", "emotion")
        if elements[e]["score"] is not None
    ]
    if not scored_elements:
        return {"elements": elements, "final": None}
    final = round(
        sum(w * s for w, s in scored_elements) / sum(w for w, _ in scored_elements), 2
    )
    return {"elements": elements, "final": final}


def score_level(score: float) -> str:
    if score >= 4.5:
        return "优"
    if score >= 3.0:
        return "中"
    return "差"


def boundary_note(score: float) -> Optional[str]:
    if 4.0 < score < 4.5:
        return "总分位于中档上限 4.0 与优档起点 4.5 之间，按中档标记并提示接近优档。"
    if 2.5 < score < 3.0:
        return "总分位于差档上限 2.5 与中档起点 3.0 之间，按差档标记并提示接近中档。"
    return None


def score_signal(score: Optional[float]) -> str:
    if score is None:
        return "不可用"
    if score >= 4.2:
        return "正向支持较强"
    if score >= 3.7:
        return "正向支持"
    if score >= 3.2:
        return "中性或轻微限制"
    return "限制性信号"


def compact_indicator(indicator: IndicatorResult) -> Dict[str, Any]:
    weight = OBJECTIVE_INDICATOR_WEIGHTS.get(indicator.key, 1.0) \
        if indicator.layer in ("acoustic", "behavior") else 1.0
    return {
        "key": indicator.key,
        "name": indicator.name,
        "elements": [ELEMENT_LABELS.get(e, e) for e in indicator.elements],
        "layer": indicator.layer,
        "available": indicator.available,
        "value": indicator.value,
        # indicator.score is retained in the audit report, but deliberately
        # omitted from the model-facing payload to avoid numeric anchoring.
        "use_policy": indicator_use_policy(indicator),
        "policy_note": REPORT_ONLY_INDICATOR_NOTE.get(indicator.key)
        or WEAK_INDICATOR_NOTE.get(indicator.key),
        "reason": indicator.reason,
    }


METRIC_INTERPRETATIONS: Dict[str, Dict[str, Any]] = {
    "volume_cv": {
        "plain_meaning": "有效语音帧的音量波动程度；必须结合阶段解释，不能简单按越小越好处理。",
        "high_score_reading": "结构化问答和答辩中音量较稳，可作为表达稳定的背景信息；试讲中的适度起伏可能是课堂强调和互动。",
        "low_score_reading": "音量起伏偏大只提示需要复核；若发生在试讲，可能是教学语气变化，不能单独作为心理素质限制性证据。",
        "use_for_elements": {
            "性格特征": "只作为声音支撑和课堂表达背景信息。",
            "情绪调控": "只在结构化问答或答辩中，且与语义断裂、长停顿、答辩无效等证据一致时弱辅助。",
        },
        "caution": "试讲中的音量变化常常来自教学强调、提问和模拟互动；不能把波动大直接等同于情绪不稳定。",
    },
    "f0_cv": {
        "plain_meaning": "基频/音高波动程度；必须结合阶段解释，试讲语调变化可能是教学感染力。",
        "high_score_reading": "结构化问答和答辩中音高变化自然，可作为表达状态背景信息；试讲中的适度起伏可说明课堂语气变化。",
        "low_score_reading": "音高波动偏大或偏小只提示需要复核；若发生在试讲，不能单独解释为紧张或情绪失控。",
        "use_for_elements": {
            "性格特征": "只作为表达自然度和教学语气背景信息。",
            "情绪调控": "主要结合答辩相对结构化问答的变化和答辩有效性观察。",
        },
        "caution": "基频受性别、嗓音条件、题材强调和算法误差影响很大；试讲阶段不按稳定性规则机械扣分。",
    },
    "pause_mean": {
        "plain_meaning": "考生相邻作答片段之间的停顿复合指标，结合停顿时长和每百字次数。",
        "high_score_reading": "停顿较少或较短，表达连续性较好。",
        "low_score_reading": "停顿偏多或偏长，可能提示组织语言压力或表达不够连贯。",
        "use_for_elements": {
            "性格特征": "辅助观察表达主动性和流畅度。",
            "情绪调控": "辅助观察临场组织是否稳定。",
        },
        "caution": "课堂活动等待、播放视频、学生互动也会造成停顿，必须结合转写内容。",
    },
    "stress_change": {
        "plain_meaning": "答辩相对结构化问答的语速、响度、基频变化率；变化越小，压力场景下越稳定。",
        "high_score_reading": "答辩阶段相对稳定，可支持情绪调控和压力下恢复能力。",
        "low_score_reading": "答辩阶段相对常规阶段变化较大，可能提示压力下表达稳定性下降。",
        "use_for_elements": {
            "情绪调控": "重点辅助观察压力场景下是否冷静、能否恢复表达。",
        },
        "caution": "答辩题难度不同会影响变化率，不能脱离题目内容评分。",
    },
    "speech_rate_mean": {
        "plain_meaning": "按转写字数和时间戳计算的平均语速；仅用于描述表达节奏，不直接参与心理素质加扣分。",
        "high_score_reading": "语速较流畅，可轻度支持表达准备度和主动性。",
        "low_score_reading": "语速过慢或过快，可能提示犹豫、紧张或抢答。",
        "use_for_elements": {
            "性格特征": "辅助观察表达主动性和外显自信。",
        },
        "caution": "语速来自 ASR 分段，不是纯音频识别，受切分误差影响。",
    },
    "speech_rate_fluct": {
        "plain_meaning": "不同作答片段语速的最大差异；差异越小，表达节奏越稳定。",
        "high_score_reading": "语速波动较小，可支持表达稳定。",
        "low_score_reading": "语速波动较大，可能提示临场组织起伏或部分题目压力较大。",
        "use_for_elements": {
            "性格特征": "辅助观察表达稳定性。",
            "情绪调控": "辅助观察临场节奏控制。",
        },
        "caution": "不同阶段任务不同，试讲与答辩天然会有节奏差异。",
    },
    "latency_mean": {
        "plain_meaning": "考官问题结束到考生开始作答的平均等待时间。",
        "high_score_reading": "响应较及时，只能很弱地支持临场反应，不能单独说明自信或心理素质较高。",
        "low_score_reading": "响应等待偏长，可能提示理解或组织语言压力。",
        "use_for_elements": {
            "性格特征": "辅助观察主动回应。",
            "情绪调控": "辅助观察临场反应和应变。",
        },
        "caution": "合理思考会增加等待时间，短等待也可能来自抢答、题目较短或切分误差，不能简单按越短越好。",
    },
    "effective_ratio": {
        "plain_meaning": "作答窗口中考生有效说话时长占比。",
        "high_score_reading": "作答连续性较好，可支持表达完整度。",
        "low_score_reading": "有效说话占比偏低，可能提示停顿、等待或表达展开不足。",
        "use_for_elements": {
            "性格特征": "辅助观察表达主动和持续性。",
            "情绪调控": "辅助观察是否能持续组织答案。",
        },
        "caution": "课堂互动和等待学生回应可能降低占比，不应机械扣分。",
    },
    "stutter_per_100": {
        "plain_meaning": "按转写文本估计的相邻重复/卡顿频次。",
        "high_score_reading": "重复卡顿较少，可支持表达流畅。",
        "low_score_reading": "重复卡顿较多，可能提示语言组织不稳。",
        "use_for_elements": {
            "性格特征": "辅助观察表达流畅度。",
            "情绪调控": "辅助观察压力下语言组织稳定性。",
        },
        "caution": "ASR 误识别和自然重复会影响该指标。",
    },
    "filler_ratio": {
        "plain_meaning": "“嗯、呃、这个、那个、就是、然后”等迟疑语气词占比。",
        "high_score_reading": "迟疑词比例较低，可支持表达从容。",
        "low_score_reading": "迟疑词比例较高，可能提示组织语言压力或口语习惯。",
        "use_for_elements": {
            "性格特征": "辅助观察外显自信和表达清晰度。",
            "情绪调控": "辅助观察压力下是否能稳定组织语言。",
        },
        "caution": "口语习惯不能直接等同于紧张或心理素质不足。",
    },
}


def value_text(value: Any) -> str:
    if value is None:
        return "不可用"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value)


def auxiliary_signal(indicator: IndicatorResult) -> Dict[str, Any]:
    if not indicator.available or indicator.value is None:
        return {
            "direction": "不可用",
            "confidence": "无",
            "max_adjustment": 0.0,
            "basis": indicator.reason or "指标不可用。",
        }
    if indicator.key in REPORT_ONLY_SIGNAL_KEYS:
        return {
            "direction": "仅报告",
            "confidence": "低",
            "max_adjustment": 0.0,
            "basis": REPORT_ONLY_INDICATOR_NOTE.get(
                indicator.key, "当前指标只用于描述，不参与心理素质校正。"
            ),
        }
    rule = AUXILIARY_SIGNAL_RULES.get(indicator.key)
    if rule is None:
        return {
            "direction": "中性",
            "confidence": "低",
            "max_adjustment": 0.0,
            "basis": "未配置方向性校正规则，不能据此改变要素分数。",
        }
    value = indicator.value
    if rule["positive"](value):
        direction = "正向辅助"
    elif rule["limiting"](value):
        direction = "限制性辅助"
    else:
        direction = "中性/混合"
    return {
        "direction": direction,
        "confidence": rule["confidence"],
        "max_adjustment": rule["max_adjustment"] if direction != "中性/混合" else 0.0,
        "basis": rule["basis"],
    }


def metric_score_reading(indicator: IndicatorResult) -> str:
    if not indicator.available:
        return indicator.reason or "该指标不可用。"
    signal = auxiliary_signal(indicator)
    return f"测量值 {value_text(indicator.value)}，方向：{signal['direction']}。"


def metric_explanation_for_model(indicator: IndicatorResult) -> Dict[str, Any]:
    base = compact_indicator(indicator)
    interpretation = METRIC_INTERPRETATIONS.get(indicator.key, {})
    signal = auxiliary_signal(indicator)
    base.update(
        {
            "plain_meaning": interpretation.get("plain_meaning", "该指标为辅助行为特征。"),
            "auxiliary_signal": signal,
            "score_reading": metric_score_reading(indicator),
            "high_score_reading": interpretation.get("high_score_reading"),
            "low_score_reading": interpretation.get("low_score_reading"),
            "use_for_elements": interpretation.get("use_for_elements", {}),
            "caution": interpretation.get(
                "caution", "该指标只能作为辅助证据，不能单独决定评分。"
            ),
        }
    )
    return base


def signal_sentence(item: Dict[str, Any]) -> str:
    signal = item.get("auxiliary_signal", {})
    direction = signal.get("direction", "中性")
    if direction == "限制性辅助":
        meaning = item.get("low_score_reading")
    elif direction == "正向辅助":
        meaning = item.get("high_score_reading")
    else:
        meaning = item.get("plain_meaning")
    return (
        f"{item['name']}：{item.get('score_reading')} "
        f"{meaning or item.get('plain_meaning')}"
    )


def element_impact_summary(metric_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    use_notes = {
        "性格特征": (
            "这些指标只能辅助判断积极、主动、自信等外显表达状态；"
            "最终仍以考生回答内容中的态度、行动倾向和稳定表现为主。"
        ),
        "情绪调控": (
            "这些指标只能辅助判断压力场景下是否稳定、是否能持续组织答案；"
            "最终仍以考生处理问题时是否冷静、有条理、公正为主。"
        ),
    }
    for element in ("性格特征", "情绪调控"):
        related = [
            item for item in metric_rows
            if element in item.get("elements", []) and item.get("available")
        ]
        positive = [
            signal_sentence(item) for item in related
            if item.get("auxiliary_signal", {}).get("direction") == "正向辅助"
        ]
        limiting = [
            signal_sentence(item) for item in related
            if item.get("auxiliary_signal", {}).get("direction") == "限制性辅助"
        ]
        result[element] = {
            "how_to_use": use_notes[element],
            "positive_auxiliary_signals": positive[:4],
            "limiting_auxiliary_signals": limiting[:4],
            "neutral_or_mixed_signal_count": len(related) - len(positive) - len(limiting),
        }
    return result


def stage_acoustic_use_policy(stage: str) -> Dict[str, str]:
    if stage == "structured_qa":
        return {
            "stage_role": "常规问答场景。",
            "volume_f0_policy": "音量和音高可弱辅助观察普通问答中的表达稳定性，但不能单独推断自信或紧张。",
            "scoring_caution": "只有同时出现长停顿、语义断裂、明显迟疑或回答无效时，才可形成限制性辅助证据。",
        }
    if stage == "teaching":
        return {
            "stage_role": "模拟课堂教学场景。",
            "volume_f0_policy": "音量和音高起伏通常来自课堂强调、提问、反馈和模拟互动，可体现教学语气变化。",
            "scoring_caution": "试讲阶段不按音量/音高越稳定越好评分；只有伴随表达破碎、长断档、课堂节奏失控或收束困难时，才可弱辅助说明压力下组织不足。",
        }
    if stage == "defense":
        return {
            "stage_role": "答辩追问场景，接近压力场景。",
            "volume_f0_policy": "音量和音高更适合与结构化问答比较，看压力场景下是否明显失衡。",
            "scoring_caution": "答辩声学变化必须结合回答是否抓住问题核心、是否完整、是否能恢复和收束；不能只凭声音变化扣分。",
        }
    return {
        "stage_role": "未知场景。",
        "volume_f0_policy": "仅作声学背景信息。",
        "scoring_caution": "不能单独据此评分。",
    }


def stage_volume_description(stage: str, volume_cv: Optional[float]) -> str:
    if volume_cv is None:
        return "音量起伏不可判断"
    if stage == "teaching":
        if volume_cv < 0.5:
            return "课堂声音输出较稳定"
        if volume_cv < 0.75:
            return "课堂声音有一定起伏，可视为教学语气和强调变化的背景信息"
        return "课堂声音起伏较大，需结合教学节奏和是否失控复核，不能直接视为情绪不稳"
    if volume_cv < 0.5:
        return "音量输出较稳定"
    if volume_cv < 0.65:
        return "音量有一定起伏"
    return "音量波动偏大，需结合停顿、迟疑和回答有效性复核"


def stage_f0_description(stage: str, f0_cv: Optional[float]) -> str:
    if f0_cv is None:
        return "基频/音高波动不可判断"
    if stage == "teaching":
        if f0_cv < 0.32:
            return "课堂语调较平稳"
        if f0_cv < 0.42:
            return "课堂语调有一定起伏，可视为提问、强调和互动中的自然变化"
        return "课堂语调起伏较大，需结合教学表达是否清楚复核，不能直接视为紧张或失控"
    if f0_cv < 0.32:
        return "基频/音高波动较平稳"
    if f0_cv < 0.38:
        return "基频/音高波动中等"
    return "基频/音高波动偏大，需结合语义组织和答辩有效性复核"


def stage_plain_summary(readings: Dict[str, Any]) -> Dict[str, str]:
    if not readings.get("available"):
        return {"summary": readings.get("reason", "阶段声学摘要不可用。")}
    result: Dict[str, str] = {}
    by_stage = readings.get("by_stage", {})
    for stage in STAGE_ORDER:
        metrics = by_stage.get(stage, {})
        label = metrics.get("label", STAGE_LABELS[stage])
        if not metrics.get("candidate_aligned_audio_seconds"):
            result[stage] = f"{label}：考生对齐音频不足，阶段声学读数不可用。"
            continue
        volume_cv = metrics.get("volume_cv_voiced")
        silence_ratio = metrics.get("silence_ratio_by_energy")
        f0_cv = metrics.get("f0_cv")
        volume_desc = stage_volume_description(stage, volume_cv)
        if silence_ratio is None:
            silence_desc = "静音比例不可判断"
        elif silence_ratio < 0.12:
            silence_desc = "静音比例较低"
        elif silence_ratio < 0.2:
            silence_desc = "静音比例中等"
        else:
            silence_desc = "静音比例偏高"
        f0_desc = stage_f0_description(stage, f0_cv)
        policy = metrics.get("stage_use_policy") or stage_acoustic_use_policy(stage)
        result[stage] = (
            f"{label}：考生对齐音频约 {metrics.get('candidate_aligned_audio_seconds')} 秒，"
            f"平均响度 {metrics.get('rms_db_mean')} dBFS，{volume_desc}；"
            f"{silence_desc}，最长静音约 {metrics.get('max_silence_seconds')} 秒；"
            f"{f0_desc}。{policy['volume_f0_policy']}{policy['scoring_caution']}"
        )
    return result


def stage_acoustic_readings(frames: Optional[AudioFrames]) -> Dict[str, Any]:
    if frames is None:
        return {"available": False, "reason": "音频不可用，未形成阶段声学摘要。"}
    readings: Dict[str, Any] = {
        "available": True,
        "silence_threshold_dbfs": frames.silence_threshold_dbfs,
        "noise_floor_dbfs": frames.noise_floor_dbfs,
        "silence_threshold_method": frames.silence_threshold_method,
        "by_stage": {},
    }
    for stage in STAGE_ORDER:
        metrics = frame_stats(
            frames,
            frames.candidate_stage_masks.get(
                stage, np.zeros(len(frames.frame_times), dtype=bool)
            ),
        )
        if not metrics.get("available"):
            readings["by_stage"][stage] = metrics
            continue
        readings["by_stage"][stage] = {
            "label": STAGE_LABELS[stage],
            "candidate_aligned_audio_seconds": round(
                metrics["frame_count"] * HOP_LENGTH / frames.sr, 2
            ),
            "rms_db_mean": metrics.get("rms_db_mean"),
            "rms_db_median": metrics.get("rms_db_median"),
            "dynamic_range_db_p90_minus_p10": metrics.get(
                "dynamic_range_db_p90_minus_p10"
            ),
            "volume_cv_voiced": metrics.get("volume_cv_voiced"),
            "f0_mean_hz": metrics.get("f0_mean_hz"),
            "f0_cv": metrics.get("f0_cv"),
            "silence_ratio_by_energy": metrics.get("silence_ratio_by_energy"),
            "long_silence_count_ge_0_3s": metrics.get("long_silence_count_ge_0_3s"),
            "max_silence_seconds": metrics.get("max_silence_seconds"),
            "stage_use_policy": stage_acoustic_use_policy(stage),
        }
    return readings


def build_llm_assistive_evidence(
    indicators: List[IndicatorResult],
    aggregation: Dict[str, Any],
    frames: Optional[AudioFrames],
) -> Dict[str, Any]:
    by_key = {indicator.key: indicator for indicator in indicators}
    core_metric_keys = [
        "stress_change",
        "speech_rate_fluct",
        "latency_mean",
        "effective_ratio",
        "filler_ratio",
    ]
    report_only_metric_keys = [
        "volume_cv",
        "f0_cv",
        "speech_rate_mean",
        "pause_mean",
        "stutter_per_100",
    ]
    selected = [
        metric_explanation_for_model(by_key[key])
        for key in core_metric_keys
        if key in by_key
    ]
    report_only = [
        metric_explanation_for_model(by_key[key])
        for key in report_only_metric_keys
        if key in by_key
    ]
    available = [item for item in selected if item["available"]]
    stronger = [
        item for item in available
        if item.get("auxiliary_signal", {}).get("direction") == "正向辅助"
    ]
    limiting = [
        item for item in available
        if item.get("auxiliary_signal", {}).get("direction") == "限制性辅助"
    ]
    stage_readings = stage_acoustic_readings(frames)
    result = {
        "available": True,
        "purpose": "给大模型评估心理素质时使用的声学/行为辅助证据；不直接替代最终评分。",
        "influence_policy": (
            "不把任何指标换算成心理素质分数，也不把指标相加；"
            "只提供方向、置信度和最多校正幅度。音量和基频必须分阶段解释："
            "试讲中的正常语气起伏不作为心理素质扣分；不能仅凭响度、基频、"
            "静音或语速判断自信、紧张或人格特征。"
        ),
        "audit_reference_result_hidden_from_model": {
            "final_score": aggregation.get("final"),
            "level": score_level(aggregation["final"]) if aggregation.get("final") is not None else "无法评分",
            "personality_score": aggregation.get("elements", {}).get("personality", {}).get("score"),
            "emotion_score": aggregation.get("elements", {}).get("emotion", {}).get("score"),
            "note": "历史聚合参考，仅用于本地审计；不提供给大模型，不作为最终评分依据。",
        },
        "stage_acoustic_readings": stage_readings,
        "key_indicator_readings": selected,
        "report_only_indicator_readings": report_only,
        "model_reading_hints": [],
    }
    if stronger:
        result["model_reading_hints"].append(
            "正向辅助信号：" + "；".join(
                f"{item['name']}={item['value']}，"
                f"方向为正向辅助，置信度{item['auxiliary_signal']['confidence']}，"
                f"最多影响{item['auxiliary_signal']['max_adjustment']}分"
                for item in stronger[:5]
            )
        )
    if limiting:
        result["model_reading_hints"].append(
            "限制性辅助信号：" + "；".join(
                f"{item['name']}={item['value']}，"
                f"方向为限制性辅助，置信度{item['auxiliary_signal']['confidence']}，"
                f"最多影响{item['auxiliary_signal']['max_adjustment']}分"
                for item in limiting[:5]
            )
        )
    stress = by_key.get("stress_change")
    if stress and stress.available:
        result["model_reading_hints"].append(
            "答辩相对结构化问答的应激变化率为 "
            f"{stress.value}，用于辅助判断压力场景下表达稳定性和情绪调控。"
        )
    if not result["model_reading_hints"]:
        result["model_reading_hints"].append(
            "未形成明显正向或限制性声学信号，应主要依据作答内容和跨阶段语义表现。"
        )
    result["for_model"] = {
        "read_this_first": (
            "以下内容已把声学/行为指标翻译为可评分语言。评分时先看 "
            "overall_plain_language_summary 和 element_impact_summary，"
            "再用 key_metric_explanations 中的原始测量值作核对。"
        ),
        "overall_plain_language_summary": result["model_reading_hints"],
        "element_impact_summary": element_impact_summary(selected),
        "stage_plain_summary": stage_plain_summary(stage_readings),
        "key_metric_explanations": selected,
        "report_only_metrics": report_only,
        "signal_policy": {
            "positive_or_limiting_signal_only": True,
            "numeric_audit_scores_hidden_from_model": True,
            "maximum_total_adjustment": 0.2,
            "requires_semantic_confirmation": True,
        },
        "strict_use_policy": (
            "不要计算或引用任何声学/行为本地参考分；只把方向性信号作为弱辅助。"
            "只有在转写语义或任务表现存在对应证据时，才可对要素判断作很小的校正，"
            "单个信号最多按其 max_adjustment 解释，总体校正不超过0.2分。"
            "不能直接替代性格特征和情绪调控的语义判断。"
        ),
    }
    result["limitations"] = [
        "响度和基频受麦克风距离、录音增益、环境噪声和视频压缩影响。",
        "音频长静音检测使用自适应阈值，但仍可能被场地噪声或 ASR 分段误差影响。",
        "语速、卡顿、迟疑词等只能说明外显表达流畅度，不能单独证明心理状态。",
    ]
    return result


def psych_method_metadata() -> Dict[str, Any]:
    return {
        "dimension": "psychological_quality",
        "framework": {
            "elements": {"性格特征": 0.45, "情绪调控": 0.55},
            "anchors": {"低点": 3.0, "中点": 3.5, "高点": 4.0},
            "levels": {"优": "≥4.5", "中": "3.0-<4.5", "差": "≤2.5"},
        },
        "layers": {
            "objective(声学+言语行为)": 0.6,
            "semantic(语义内容)": 0.4,
        },
        "weight_policy": "当前权重为工程暂定权重，仅用于生成本地审计参考；区分度弱或易误导的客观指标只报告不计分。该审计聚合不提供给大模型，也不作为最终评分依据。",
        "stage_specific_acoustic_policy": "音量波动和基频波动不再作为全程统一的心理素质方向性信号；它们只报告并按阶段解释。试讲阶段的音量/音高起伏通常来自教学强调、提问、反馈和模拟互动，不作为心理素质扣分。",
        "objective_indicator_weights": OBJECTIVE_INDICATOR_WEIGHTS,
        "report_only_indicator_note": REPORT_ONLY_INDICATOR_NOTE,
        "weak_indicator_note": WEAK_INDICATOR_NOTE,
        "indicator_mapping": "每个指标按 ANCHORS 中的 (阈值,分值) 锚点做分段线性映射，区间内线性插值、两端截断；该映射仅用于本地审计和阈值复核。模型评分输入只使用方向性辅助信号。",
        "limitations": [
            "全部指标为外显行为/词汇近似统计，不能单独诊断心理状态或人格。",
            "卡顿、自我肯定等文本指标基于正则与词表匹配，未做语境消歧。",
            "响度与基频受录音设备、距离和环境噪声影响。",
            "试讲阶段的声学起伏可能体现教学表达和课堂感染力，不能按普通问答稳定性标准机械解释。",
            "应激场景以“答辩 vs 结构化问答”近似，未区分追问强度。",
            "语速来自 ASR 分段时间戳，含转写切分误差。",
        ],
    }


def evaluate_loaded_segments(
    segments: List[Segment],
    boundaries: Dict[str, Any],
    audio_path: Optional[Path] = None,
    *,
    no_audio: bool = False,
    require_audio: bool = False,
) -> Dict[str, Any]:
    warnings: List[str] = []
    if not any(s.role == "candidate" for s in segments):
        warnings.append(
            "未能确认考生身份，心理素质方向性辅助信号可能混入其他说话人。"
        )

    frames: Optional[AudioFrames] = None
    audio_meta: Dict[str, Any] = {"used": False}
    if audio_path and not no_audio:
        try:
            if sf is None:
                raise RuntimeError("缺少 soundfile，无法读取抽取后的 WAV。")
            with tempfile.TemporaryDirectory(prefix="psych_eval_audio_") as temp:
                duration = float(boundaries["excluded_after"])
                wav_path = Path(temp) / "interview_16k.wav"
                extract_audio_to_wav(audio_path, duration, wav_path)
                frames = compute_audio_frames(wav_path, segments, boundaries)
            audio_meta = {
                "used": True,
                "source": str(audio_path),
                "analyzed_seconds": round(frames.duration, 2),
                "sample_rate": frames.sr,
                "frame_ms": round(HOP_LENGTH / frames.sr * 1000, 2),
                "f0_available": frames.f0 is not None,
                "noise_floor_dbfs": frames.noise_floor_dbfs,
                "silence_threshold_dbfs": frames.silence_threshold_dbfs,
                "silence_threshold_method": frames.silence_threshold_method,
                "note": "仅分析 [0, excluded_after] 区间；帧级特征按考生时间窗聚合。",
            }
        except Exception as error:
            if require_audio:
                raise
            warnings.append(f"音频特征提取失败，已降级为纯转写模式：{error}")
            audio_meta = {"used": False, "error": str(error)}
    elif no_audio:
        audio_meta = {"used": False, "note": "--no-audio 指定跳过音频指标。"}

    indicators = build_indicators(segments, boundaries, frames)
    aggregation = aggregate(indicators)
    final_score = aggregation["final"]
    stage_overview: Dict[str, Any] = {}
    for stage in STAGE_ORDER:
        cand = stage_segments(segments, stage, "candidate")
        all_segs = stage_segments(segments, stage)
        stage_overview[stage] = {
            "label": STAGE_LABELS[stage],
            "all_segments": len(all_segs),
            "candidate_segments": len(cand),
            "candidate_chars": sum(chinese_char_count(s.text) for s in cand),
            "candidate_speech_seconds": round(sum(s.duration for s in cand), 2),
        }

    result: Dict[str, Any]
    if final_score is not None:
        result = {
            "final_score": final_score,
            "level": score_level(final_score),
            "boundary_note": boundary_note(final_score),
            "personality_score": aggregation["elements"]["personality"]["score"],
            "emotion_score": aggregation["elements"]["emotion"]["score"],
            "audit_only": True,
            "note": "本地审计参考分，不提供给大模型，不作为最终评分依据。",
        }
    else:
        result = {"final_score": None, "level": "无法评分", "reason": "无可用指标"}

    return {
        "available": final_score is not None,
        "method": psych_method_metadata(),
        "input": {"audio": str(audio_path) if audio_path else None, "audio_meta": audio_meta},
        "warnings": warnings,
        "stage_overview": stage_overview,
        "indicators": [
            {
                "key": i.key,
                "name": i.name,
                "elements": list(i.elements),
                "layer": i.layer,
                "available": i.available,
                "value": i.value,
                "score": i.score,
                "score_weight": OBJECTIVE_INDICATOR_WEIGHTS.get(i.key, 1.0)
                if i.layer in ("acoustic", "behavior") else 1.0,
                "use_policy": indicator_use_policy(i),
                "policy_note": REPORT_ONLY_INDICATOR_NOTE.get(i.key)
                or WEAK_INDICATOR_NOTE.get(i.key),
                "reason": i.reason,
                "detail": i.detail,
            }
            for i in indicators
        ],
        "aggregation": aggregation,
        "anchors": {k: [list(a) for a in v] for k, v in ANCHORS.items()},
        "llm_assistive_evidence": build_llm_assistive_evidence(
            indicators, aggregation, frames
        ),
        "result": result,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", required=True, type=Path, help="讯飞转写 JSON")
    parser.add_argument("--audio", type=Path, help="可选音频或视频文件（ffmpeg 可读取格式）")
    parser.add_argument("--segments", type=Path, help="可选阶段切分结果 segments.json")
    parser.add_argument("--output", type=Path, default=Path("psych_quality_report.json"))
    parser.add_argument("--no-audio", action="store_true", help="跳过音频指标，仅用转写")
    parser.add_argument("--require-audio", action="store_true", help="音频抽取失败时报错退出而非降级")
    parser.add_argument(
        "--silence-threshold-dbfs",
        type=float,
        default=SILENCE_THRESHOLD_DBFS,
        help="静音能量阈值，默认 -45 dBFS",
    )
    parser.add_argument(
        "--pause-min-seconds",
        type=float,
        default=PAUSE_MIN_SECONDS,
        help="计入停顿的最小静音时长，默认 0.3 秒",
    )
    return parser.parse_args()


def main() -> int:
    global SILENCE_THRESHOLD_DBFS, PAUSE_MIN_SECONDS
    args = parse_args()
    SILENCE_THRESHOLD_DBFS = args.silence_threshold_dbfs
    PAUSE_MIN_SECONDS = args.pause_min_seconds

    if not args.transcript.exists():
        raise SystemExit(f"找不到转写文件：{args.transcript}")
    if args.audio and not args.audio.exists():
        raise SystemExit(f"找不到音频/视频文件：{args.audio}")
    if args.segments and not args.segments.exists():
        raise SystemExit(f"找不到阶段切分文件：{args.segments}")

    segments = load_segments(args.transcript)

    if args.segments:
        boundaries = apply_segments_file({}, args.segments)
    else:
        boundaries = detect_boundaries(segments)
    assign_stages(segments, boundaries)

    try:
        psych_reference = evaluate_loaded_segments(
            segments,
            boundaries,
            args.audio,
            no_audio=args.no_audio,
            require_audio=args.require_audio,
        )
    except Exception as error:
        raise SystemExit(f"音频特征提取失败：{error}")

    report: Dict[str, Any] = {
        "method": psych_reference["method"],
        "input": {
            "transcript": str(args.transcript),
            "audio": str(args.audio) if args.audio else None,
            "roles": roles,
            "boundaries_source": boundaries.get("source"),
            "audio_meta": psych_reference["input"]["audio_meta"],
        },
        "boundaries": {
            stage: boundaries[stage] for stage in STAGE_ORDER
        },
        "excluded_after": boundaries["excluded_after"],
        "boundary_notes": boundaries.get("detection_notes", []),
        "stage_overview": psych_reference["stage_overview"],
        "warnings": psych_reference["warnings"],
        "indicators": psych_reference["indicators"],
        "aggregation": psych_reference["aggregation"],
        "anchors": psych_reference["anchors"],
        "llm_assistive_evidence": psych_reference["llm_assistive_evidence"],
        "result": psych_reference["result"],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(f"已生成：{args.output}")
    final_score = report["result"].get("final_score")
    if final_score is not None:
        print(
            "心理素质本地审计参考：总分 {score}（{level}）｜性格特征 {p}｜情绪调控 {e}".format(
                score=final_score,
                level=report["result"]["level"],
                p=report["result"]["personality_score"],
                e=report["result"]["emotion_score"],
            )
        )
    else:
        print("心理素质：无可用指标，未能评分，请检查输入。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit("已取消。")
    except Exception as error:
        print(f"运行失败：{error}", file=sys.stderr)
        raise SystemExit(1)
