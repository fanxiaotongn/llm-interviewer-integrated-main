"""Agent9：基于原始面试材料的独立整体评估。"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from agents.qwen_client import call_json, file_as_data_url, load_env


MAX_INLINE_MEDIA_BYTES = 14_000_000
VIDEO_FPS = 1
VIDEO_WIDTH = 640
STAGE_NAMES = {
    "structured_qa": "结构化问答",
    "teaching": "试讲",
    "teaching_demo": "试讲",
    "defense": "答辩问答",
    "defense_qa": "答辩问答",
}


def _resolve(root: Path, value: str | Path | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


def _load_manifest(candidate_root: Path) -> dict[str, Any]:
    manifest_path = candidate_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Agent9 缺少考生 manifest：{manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _question_material(manifest: dict[str, Any]) -> dict[str, Any]:
    question = manifest.get("question", {})
    return {
        key: question[key]
        for key in ("subject", "grade", "chapter", "title", "text", "sidebar", "requirements")
        if key in question
    }


def _transcript_for_stage(
    facts: dict[str, Any], stage_name: str, start: float, end: float
) -> list[dict[str, Any]]:
    aliases = {
        "structured_qa": {"structured_qa"},
        "teaching_demo": {"teaching", "teaching_demo"},
        "defense_qa": {"defense", "defense_qa"},
    }
    accepted = aliases.get(stage_name, {stage_name})
    rows = []
    for item in facts.get("transcript", {}).get("items", []):
        try:
            item_start = float(item["start"])
            item_end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if item_end < start or item_start > end:
            continue
        if item.get("stage") and item["stage"] not in accepted:
            continue
        rows.append({
            "start": item_start,
            "end": item_end,
            "speaker_id": item.get("speaker"),
            "role": item.get("role"),
            "text": str(item.get("text", "")),
        })
    return rows


def _compress_video(video: Path, work_dir: Path, stage_id: str) -> tuple[Path, str | None]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Agent9 需要 ffmpeg 将阶段视频降采样后提交给多模态模型")
    work_dir.mkdir(parents=True, exist_ok=True)
    compressed = work_dir / f"{stage_id}_{VIDEO_FPS}fps.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
            "-vf", f"fps={VIDEO_FPS},scale={VIDEO_WIDTH}:-2",
            "-c:v", "libx264", "-preset", "veryfast", "-b:v", "110k",
            "-maxrate", "130k", "-bufsize", "260k", "-c:a", "aac",
            "-b:a", "48k", "-ac", "1", str(compressed),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if compressed.stat().st_size > MAX_INLINE_MEDIA_BYTES:
        raise RuntimeError(f"压缩后的视频仍超过接口大小限制：{stage_id}")
    return compressed, f"已降采样至{VIDEO_FPS}帧/秒并缩放至{VIDEO_WIDTH}px宽"


def _redact_examiner_page(image_path: Path, work_dir: Path, page_number: Any) -> Path:
    from PIL import Image, ImageDraw

    work_dir.mkdir(parents=True, exist_ok=True)
    output = work_dir / f"lesson_plan_page_{page_number}_redacted.png"
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, int(image.height * 0.78), image.width, image.height), fill="white")
    image.save(output, format="PNG")
    return output


def _stage_prompt(
    stage_name: str,
    start: float,
    end: float,
    question: dict[str, Any],
    transcript: list[dict[str, Any]],
    lesson_plan_note: str | None,
    compression_note: str | None,
) -> str:
    return "\n".join([
        f"你正在独立评估教师资格面试的{stage_name}阶段。",
        f"该视频在完整面试中的绝对时间范围为{start:.2f}至{end:.2f}秒。",
        "引用时间必须使用完整视频绝对秒数。视频是主要证据，转录可能有识别错误。",
        "speaker_id 未映射时不得猜测角色。不得查看或推断任何考官分数。",
        "只评价整体表现、阶段任务完成、教学连贯性、重要优势和需复核风险，不给八维分数、总分或等级。",
        "观察事实与评价推断分开。无法确认时明确标记。不要评价无法从材料观察的学生真实学习效果。",
        f"视频处理说明：{compression_note or '保留原视频输入。'}",
        f"教案说明：{lesson_plan_note or '本阶段未附教案图片。'}",
        "题目与要求：",
        json.dumps(question, ensure_ascii=False),
        "带时间戳转录：",
        json.dumps(transcript, ensure_ascii=False),
        "仅输出 JSON，包含 stage, summary, observations, strengths, risks, review_flags, evidence, limitations, confidence。",
        "每条 evidence 包含 full_video_start、full_video_end、observation、interpretation。",
    ])


def _summarize_prompt(
    question: dict[str, Any],
    stage_reviews: list[dict[str, Any]],
    lesson_plan_note: str,
) -> str:
    return "\n".join([
        "你是教师资格面试总考官。综合各阶段独立观察，形成一份不含分项分数的整体评估。",
        "本次初评必须独立于 Agent1–8 的评分和结论。不要生成八维分数、总分、等级或资格决定。",
        "评价任务完成、阶段连贯性、教学组织与互动、主要优势和风险，并指出应交仲裁核查的事项。",
        "仅保留可从阶段观察核实的证据和完整视频绝对时间。若阶段观察的证据时间超出该阶段边界，标记待人工核对，不要猜测修正。",
        "对试讲时长只按题目要求和 facts 给出的阶段边界计算，并说明边界依据。",
        "说话人身份不确定、ASR不确定或画面采样受限时，降低置信度并说明。",
        "不要推断人格、心理诊断或未提供的学生真实学习效果。",
        f"教案处理：{lesson_plan_note}",
        "题目与要求：",
        json.dumps(question, ensure_ascii=False),
        "各阶段观察及其绝对时间边界：",
        json.dumps(stage_reviews, ensure_ascii=False),
        "仅输出 JSON，包含 overall_assessment, stage_assessments, strengths, risks, review_flags, evidence, material_limitations, confidence。",
    ])


def evaluate(
    facts: dict[str, Any],
    candidate_root: str | Path,
    env_file: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """独立评估面试三个阶段，再综合为总考官意见。"""
    load_env(env_file)
    root = Path(candidate_root)
    manifest = _load_manifest(root)
    question = _question_material(manifest)
    if not question.get("text") or not question.get("requirements"):
        raise ValueError("Agent9 需要题目正文和任务要求")

    output_root = Path(facts.get("_asset_root") or root)
    work_dir = output_root / "processed" / "_work" / "agent9"
    lesson_pages = manifest.get("lesson_plan", {}).get("pages", [])
    lesson_plan_images: list[tuple[int, Path]] = []
    for page in lesson_pages:
        image_path = _resolve(root, page.get("path"))
        if image_path and image_path.is_file():
            lesson_plan_images.append((int(page.get("page", len(lesson_plan_images) + 1)), image_path))
    redacted_page_paths: dict[int, Path] = {}
    ocr_pages = facts.get("lesson_plan", {}).get("pages", [])
    last_page_number = lesson_plan_images[-1][0] if lesson_plan_images else None
    for page_number, image_path in lesson_plan_images:
        ocr_page = next(
            (page for page in ocr_pages if int(page.get("page", -1)) == page_number),
            {},
        )
        has_examiner_marking = re.search(
            r"等第|主考官|考官评分|考官评语",
            str(ocr_page.get("ocr_text", "")),
        )
        is_unverified_last_page = page_number == last_page_number and len(lesson_plan_images) > 1
        if has_examiner_marking or is_unverified_last_page:
            redacted_page_paths[page_number] = _redact_examiner_page(
                image_path, work_dir, page_number,
            )
    lesson_plan_note = (
        "提供考生教案页面；检测到考官标记或无法确认的末页已遮挡页底区域。"
        if lesson_plan_images else "未找到可用教案图片。"
    )

    stages = manifest.get("media", {}).get("stages", [])
    stage_boundaries = facts.get("stages", {}).get("items", {})
    stage_reviews: list[dict[str, Any]] = []
    usage: dict[str, Any] = {"calls": 0, "stage_calls": [], "synthesis": None}
    failures: list[str] = []
    model = os.getenv("QWEN_OMNI_MODEL", "qwen3.5-omni-plus")

    for stage in stages:
        stage_id = str(stage.get("stage_id", ""))
        stage_key = str(stage.get("stage_name", stage_id))
        boundary_key = {
            "teaching_demo": "teaching",
            "defense_qa": "defense",
        }.get(stage_key, stage_key)
        boundary = stage_boundaries.get(boundary_key, {})
        try:
            start = float(boundary.get("start", stage.get("video", {}).get("start_sec_in_full", 0)))
            end = float(boundary.get("end", stage.get("video", {}).get("end_sec_in_full", start)))
        except (TypeError, ValueError):
            failures.append(f"{stage_id}: 缺少有效的阶段时间边界")
            continue
        source_video = _resolve(root, stage.get("video", {}).get("path"))
        if not source_video or not source_video.is_file():
            failures.append(f"{stage_id}: 阶段视频缺失")
            continue
        display_name = STAGE_NAMES.get(stage_key, stage_key)
        try:
            video, compression_note = _compress_video(source_video, work_dir, stage_id)
            transcript_rows = _transcript_for_stage(facts, stage_key, start, end)
            content = [{
                "type": "video_url",
                "video_url": {"url": file_as_data_url(video)},
            }]
            stage_lesson_note = None
            if stage_key == "teaching_demo":
                for page_number, image_path in lesson_plan_images:
                    image_path = redacted_page_paths.get(page_number, image_path)
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": file_as_data_url(image_path)},
                    })
                stage_lesson_note = lesson_plan_note
            content.append({
                "type": "text",
                "text": _stage_prompt(
                    display_name, start, end, question, transcript_rows,
                    stage_lesson_note, compression_note,
                ),
            })
            result, call_usage = call_json(
                "你是教师资格面试总考官的多模态观察模块。只基于所给材料作审慎、可核查的判断。",
                content,
                env_file,
            )
            stage_reviews.append({
                "stage": stage_key,
                "display_name": display_name,
                "time_boundary": {"start": start, "end": end},
                "result": result,
                "video_input": "compressed_1fps",
                "limitations": [compression_note] if compression_note else [],
            })
            usage["stage_calls"].append({"stage": stage_key, **call_usage})
            usage["calls"] += 1
        except Exception as error:
            failures.append(f"{stage_id}: {error}")

    if not stage_reviews:
        raise RuntimeError("Agent9 未能完成任何阶段观察：" + "；".join(failures))

    summary_prompt = _summarize_prompt(question, stage_reviews, lesson_plan_note)
    try:
        overall, synthesis_usage = call_json(
            "你是教师资格面试总考官。请形成独立、审慎且有证据边界的整体评估，只输出 JSON。",
            [{"type": "text", "text": summary_prompt}],
            env_file,
        )
    except Exception as error:
        failures.append(f"总评汇总失败：{error}")
        overall, synthesis_usage = None, {"error": str(error)}
    usage["synthesis"] = synthesis_usage
    usage["calls"] += 1
    limitations = [
        "Agent9 独立评估未接收 Agent1–8 的分数或结论。",
        "Agent9 输出不直接参与八维总分计算。",
    ]
    if failures:
        limitations.extend(failures)
    if not lesson_plan_images:
        limitations.append("未能提供教案页面。")
    return {
        "status": "incomplete" if failures else "completed",
        "model": model,
        "overall_review": overall,
        "stage_reviews": stage_reviews,
        "input_coverage": {
            "stages_expected": len(stages),
            "stages_reviewed": len(stage_reviews),
            "lesson_plan_pages": len(lesson_plan_images),
            "examiner_grade_excluded": bool(redacted_page_paths),
            "reference_scores_excluded": True,
            "stage_failures": failures,
        },
        "material_limitations": limitations,
    }, usage
