"""Qwen-Omni 的轻量 OpenAI-compatible 客户端。"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_REQUEST_LOCK = threading.Lock()
_ACCOUNT_ERROR: str | None = None


class QwenAccountError(RuntimeError):
    """账户计费状态阻止调用；同一进程中不再提交后续 Qwen 请求。"""


def load_env(path: Path | None = None) -> None:
    path = path or Path(".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def file_as_data_url(path: str | Path) -> str:
    file_path = Path(path)
    mime = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def file_as_audio_data(path: str | Path) -> str:
    """DashScope input_audio 采用官方示例的 data:;base64 前缀。"""
    file_path = Path(path)
    encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return f"data:;base64,{encoded}"


def parse_json(text: str) -> dict[str, Any]:
    value = text.strip()
    match = JSON_FENCE.search(value)
    if match:
        value = match.group(1).strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"Qwen response must be a JSON object (received {type(parsed).__name__})")
    return parsed


def _read_stream(response: Any) -> tuple[str, dict[str, Any]]:
    """读取兼容接口的 SSE 文本增量和末尾 usage；不保存原始媒体内容。"""
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    for raw_line in response:
        line = raw_line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        event = json.loads(data)
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str):
                chunks.append(content)
            elif isinstance(content, list):
                chunks.extend(str(item.get("text", "")) for item in content if isinstance(item, dict))
            finish_reason = choice.get("finish_reason") or finish_reason
    text = "".join(chunks).strip()
    if not text:
        raise ValueError(f"Qwen returned empty text (finish_reason={finish_reason})")
    return text, usage


def _http_error_detail(error: urllib.error.HTTPError) -> str:
    """仅提取服务端错误码/说明，不记录请求中的考生媒体。"""
    try:
        payload = json.loads(error.read().decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    detail = payload.get("error", payload)
    if not isinstance(detail, dict):
        return ""
    return f"{detail.get('code', '')}: {detail.get('message', '')}"[:350].strip(": ")


def call_json(
    system: str,
    content: list[dict[str, Any]],
    env_file: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    global _ACCOUNT_ERROR
    load_env(env_file)
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not configured")
    base_url = os.getenv(
        "DASHSCOPE_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ).rstrip("/")
    payload = {
        "model": os.getenv("QWEN_OMNI_MODEL", "qwen3.5-omni-plus"),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        "temperature": 0.0,
        "modalities": ["text"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    # DashScope 兼容接口支持 JSON 模式，减少多模态输出中的截断和 Markdown 包裹。
    if os.getenv("QWEN_JSON_MODE", "true").lower() not in {"0", "false", "no"}:
        payload["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    # Agent3/4/7 会并行启动；对同一模型串行发送，避免视频 token 瞬时叠加。
    with _REQUEST_LOCK:
        if _ACCOUNT_ERROR:
            raise QwenAccountError(_ACCOUNT_ERROR)
        retry_count = max(0, int(os.getenv("QWEN_OMNI_RETRY_COUNT", "2")))
        for attempt in range(retry_count + 1):
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=int(os.getenv("QWEN_OMNI_TIMEOUT_SECONDS", "300")),
                ) as response:
                    response_content, usage = _read_stream(response)
                return parse_json(response_content), usage
            except urllib.error.HTTPError as error:
                detail = _http_error_detail(error)
                if detail.startswith("Arrearage:") or detail.startswith("isv.OUT_OF_SERVICE:"):
                    _ACCOUNT_ERROR = f"Qwen HTTP {error.code}: {detail}"
                    raise QwenAccountError(_ACCOUNT_ERROR) from error
                if error.code != 429 or attempt == retry_count:
                    raise RuntimeError(f"Qwen HTTP {error.code}: {detail or error.reason}") from error
                retry_after = error.headers.get("Retry-After") if error.headers else None
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 60.0
                time.sleep(min(max(delay, 1.0), 120.0))
            except (ValueError, json.JSONDecodeError):
                if attempt == retry_count:
                    raise
                time.sleep(2.0)
    raise RuntimeError("Qwen retry loop exited unexpectedly")
