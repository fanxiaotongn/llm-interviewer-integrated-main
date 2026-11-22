"""DeepSeek 文本调用的轻量客户端。"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any


JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def load_env(path: Path | None = None) -> None:
    path = path or Path(".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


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
        raise ValueError("DeepSeek response must be a JSON object")
    return parsed


def call_json(system: str, user: str, env_file: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    load_env(env_file)
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not configured")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.0,
        "stream": False,
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=int(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "300"))) as response:
        body = json.loads(response.read().decode("utf-8"))
    content = str(body["choices"][0]["message"]["content"])
    return parse_json(content), body.get("usage", {})

