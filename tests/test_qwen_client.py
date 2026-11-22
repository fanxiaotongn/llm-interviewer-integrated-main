"""Qwen 流式 JSON 和限流恢复的离线测试。"""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from agents import qwen_client


def _stream(*events: dict) -> io.BytesIO:
    lines = [b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n\n" for event in events]
    return io.BytesIO(b"".join(lines) + b"data: [DONE]\n\n")


class QwenClientTests(unittest.TestCase):
    def test_streamed_json_and_usage_are_collected(self) -> None:
        response = _stream(
            {"choices": [{"delta": {"content": '{"evidence":'}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": '[1]}'}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
        )
        with patch.dict(qwen_client.os.environ, {"DASHSCOPE_API_KEY": "test-key", "QWEN_OMNI_RETRY_COUNT": "0"}), \
             patch.object(qwen_client.urllib.request, "urlopen", return_value=response) as urlopen:
            result, usage = qwen_client.call_json("system", [{"type": "text", "text": "JSON"}], Path("missing.env"))
        self.assertEqual(result, {"evidence": [1]})
        self.assertEqual(usage["prompt_tokens"], 3)
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["modalities"], ["text"])
        self.assertEqual(payload["response_format"], {"type": "json_object"})

    def test_429_waits_then_retries_once(self) -> None:
        limited = urllib.error.HTTPError("url", 429, "Too Many Requests", {"Retry-After": "1"}, None)
        response = _stream({"choices": [{"delta": {"content": '{"ok":true}'}, "finish_reason": "stop"}]})
        with patch.dict(qwen_client.os.environ, {"DASHSCOPE_API_KEY": "test-key", "QWEN_OMNI_RETRY_COUNT": "1"}), \
             patch.object(qwen_client.urllib.request, "urlopen", side_effect=[limited, response]) as urlopen, \
             patch.object(qwen_client.time, "sleep") as sleep:
            result, _ = qwen_client.call_json("system", [{"type": "text", "text": "JSON"}], Path("missing.env"))
        self.assertEqual(result, {"ok": True})
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(1.0)

    def test_billing_error_stops_later_requests(self) -> None:
        error_body = io.BytesIO(b'{"error":{"code":"Arrearage","message":"account unavailable"}}')
        blocked = urllib.error.HTTPError("url", 400, "Bad Request", {}, error_body)
        with patch.dict(qwen_client.os.environ, {"DASHSCOPE_API_KEY": "test-key"}), \
             patch.object(qwen_client, "_ACCOUNT_ERROR", None), \
             patch.object(qwen_client.urllib.request, "urlopen", side_effect=blocked) as urlopen:
            for _ in range(2):
                with self.assertRaisesRegex(qwen_client.QwenAccountError, "Arrearage"):
                    qwen_client.call_json("system", [{"type": "text", "text": "JSON"}], Path("missing.env"))
            self.assertEqual(urlopen.call_count, 1)


if __name__ == "__main__":
    unittest.main()
