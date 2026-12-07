"""Independent JSON clients. No paid calls happen during import, preview or tests."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


class ModelError(RuntimeError):
    pass


OUTPUT_DEFAULTS = {'c1_task': 8192, 'assess': 32768, 'audit': 32768, 'board': 8192}


def output_budget(stage):
    family = next((name for name in OUTPUT_DEFAULTS
                   if stage == name or stage.startswith(name + '_')), None)
    family = family or 'c1_task'
    value = os.getenv('AGENT7_MAX_OUTPUT_TOKENS_' + family.upper())
    if value is None:
        value = os.getenv('AGENT7_NEW_MAX_OUTPUT_TOKENS', str(OUTPUT_DEFAULTS[family]))
    try:
        budget = int(value)
    except (ValueError, TypeError):
        raise ModelError('输出预算必须为正整数：' + family) from None
    if budget <= 0:
        raise ModelError('输出预算必须为正整数：' + family)
    return budget


def load_env(path: Path | None) -> None:
    if path and path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def parse_json(content: str) -> dict:
    content = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.S | re.I)
    if fenced:
        content = fenced.group(1)
    result = _decoder().decode(content)
    if not isinstance(result, dict):
        raise ModelError("模型根节点必须是JSON对象")
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def _decoder():
    return json.JSONDecoder(object_pairs_hook=_unique_object,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def complete_object_prefix(content):
    """Read only complete leading members, stopping at the first malformed value.

    Never balance brackets, append guessed values or scan beyond a broken member.
    Extracted subcontracts must still pass all source and scoring validation.
    """
    if not isinstance(content, str):
        return {}
    text = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S | re.I)
    if fenced:
        text = fenced.group(1).strip()
    if not text.startswith('{'):
        return {}
    decoder, result, pos = _decoder(), {}, 1
    while True:
        pos = _skip_space(text, pos)
        try:
            key, end = decoder.raw_decode(text, pos)
            if not isinstance(key, str) or key in result:
                return {}  # ambiguous root keys are never reused
            end = _skip_space(text, end)
            if end >= len(text) or text[end] != ':':
                return result
            value, end = decoder.raw_decode(text, _skip_space(text, end + 1))
            end = _skip_space(text, end)
            if end >= len(text) or text[end] not in ',}':
                return result
            result[key] = value
            if text[end] == '}':
                return result
            pos = end + 1
        except (ValueError, TypeError):
            return result


def _skip_space(text, pos):
    while pos < len(text) and text[pos] in ' \t\r\n':
        pos += 1
    return pos


def json_error_details(error):
    detail = {'message': str(error)}
    if isinstance(error, json.JSONDecodeError):
        detail.update(line=error.lineno, column=error.colno, position=error.pos)
    return detail


def endpoint(base: str) -> str:
    base = base.rstrip("/")
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def image_url(path: str) -> str:
    source = Path(path)
    mime = mimetypes.guess_type(source.name)[0] or "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(source.read_bytes()).decode("ascii")


def call_model(stage: str, system: str, user: str, images: list[dict] | None = None) -> tuple[dict, dict]:
    board = stage == "board"
    key_name = "DASHSCOPE_API_KEY" if board else "DEEPSEEK_API_KEY"
    key = os.getenv(key_name, "").strip()
    if not key:
        raise ModelError(f"缺少{key_name}")
    base = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1") if board else os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model = os.getenv("QWEN_OMNI_MODEL", "qwen3.5-omni-plus") if board else os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    content = ([{"type": "image_url", "image_url": {"url": image_url(row["path"])}} for row in images or []]
               + [{"type": "text", "text": user}]) if board else user
    max_tokens = output_budget(stage)
    payload = {"model": model, "temperature": 0, "stream": board, "max_tokens": max_tokens,
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
    if board:
        payload.update(modalities=["text"], stream_options={"include_usage": True},
                       response_format={"type": "json_object"})
    elif os.getenv("AGENT7_NEW_TEXT_JSON_MODE", "1") != "0":
        payload["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(endpoint(base), data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=int(os.getenv("AGENT7_NEW_TIMEOUT_SECONDS", "300"))) as response:
                if board:
                    chunks, usage, finish = [], {}, None
                    for raw in response:
                        line = raw.decode("utf-8").strip()
                        if not line.startswith("data:"):
                            continue
                        if line[5:].strip() == "[DONE]":
                            break
                        event = json.loads(line[5:])
                        usage = event.get("usage") or usage
                        for choice in event.get("choices") or []:
                            piece = (choice.get("delta") or {}).get("content")
                            if isinstance(piece, str):
                                chunks.append(piece)
                            elif isinstance(piece, list):
                                chunks.extend(row.get("text", "") for row in piece if isinstance(row, dict))
                            finish = choice.get("finish_reason") or finish
                    answer = "".join(chunks)
                else:
                    body = json.loads(response.read().decode("utf-8"))
                    choice = body["choices"][0]
                    answer, finish, usage = choice["message"]["content"], choice.get("finish_reason"), body.get("usage", {})
            if finish != "stop":
                error = ModelError(f"{stage}输出未正常完成，finish_reason={finish}")
                error.partial_response = {"content": answer, "finish_reason": finish, "model": model,
                                          "max_output_tokens": max_tokens, "usage": usage}
                raise error
            try:
                parsed = parse_json(answer)
            except (ValueError, TypeError, ModelError) as parse_error:
                detail = json_error_details(parse_error)
                error = ModelError(f"{stage}返回不是有效JSON：{detail['message']}；原始返回另存，不发布分数")
                error.partial_response = {"content": answer, "finish_reason": finish, "model": model,
                                          "max_output_tokens": max_tokens, "usage": usage, 'json_error': detail}
                raise error from None
            return parsed, {"model": model, "request_attempts": attempt + 1,
                            "max_output_tokens": max_tokens, "usage": usage}
        except urllib.error.HTTPError as error:
            # Do not persist raw service messages, headers or request bodies.
            if error.code not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                raise ModelError(f"{stage}模型HTTP {error.code}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise ModelError(f"{stage}模型连接失败或超时") from None
        time.sleep(2 ** attempt)
    raise ModelError("请求未完成")
