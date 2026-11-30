from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from .models import AgentResponse, ContractError


DEFAULT_ENDPOINT = "https://spark-api-open.xf-yun.com/v1/chat/completions"
RETRYABLE_CODES = {10007, 11202, 11203}


class SparkError(RuntimeError):
    pass


@dataclass
class CallBudget:
    max_calls: int
    calls: int = 0
    total_tokens: int = 0

    def reserve(self) -> None:
        if self.calls >= self.max_calls:
            raise SparkError(f"Call budget exhausted: {self.calls}/{self.max_calls}")
        self.calls += 1

    def record_tokens(self, value: int) -> None:
        self.total_tokens += max(0, int(value))


def parse_json_content(content: str) -> Dict[str, Any]:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re_strip_fence(text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ContractError(f"Model did not return a JSON object: {exc}") from exc
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ContractError("Model response must be a JSON object")
    return value


def re_strip_fence(text: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


class SparkHTTPClient:
    def __init__(
        self,
        api_password: Optional[str] = None,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = "lite",
        cache_dir: Optional[Path] = None,
        budget: Optional[CallBudget] = None,
        timeout_seconds: int = 60,
        retries: int = 2,
    ) -> None:
        self.api_password = api_password or os.environ.get("SPARK_API_PASSWORD", "")
        if not self.api_password:
            raise SparkError("SPARK_API_PASSWORD is not set")
        self.endpoint = endpoint
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.budget = budget or CallBudget(max_calls=1)
        self.timeout_seconds = timeout_seconds
        self.retries = retries

    def build_request_body(self, agent: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
        return {
            "model": self.model,
            "user": f"saferecover-{agent}",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "top_k": 1,
            "stream": False,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }

    def _cache_path(self, body: Dict[str, Any]) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def call_json(self, agent: str, prompt: str, max_tokens: int) -> AgentResponse:
        body = self.build_request_body(agent, prompt, max_tokens)
        cache_path = self._cache_path(body)
        if cache_path and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            return AgentResponse(parse_json_content(cached["content"]), cached.get("usage") or {}, cached.get("sid", ""), True)

        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=encoded,
            method="POST",
            headers={"Authorization": f"Bearer {self.api_password}", "Content-Type": "application/json"},
        )
        last_error: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            # Count actual HTTP attempts, including retries, so max_calls is a
            # hard external-usage ceiling rather than a logical-call estimate.
            self.budget.reserve()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    raw = json.loads(response.read().decode("utf-8"))
                code = int(raw.get("code", 0))
                if code != 0:
                    if code in RETRYABLE_CODES and attempt < self.retries:
                        time.sleep(2**attempt)
                        continue
                    raise SparkError(f"Spark error {code}: {raw.get('message', '')}")
                content = raw["choices"][0]["message"]["content"]
                usage = raw.get("usage") or {}
                self.budget.record_tokens(int(usage.get("total_tokens", 0)))
                if cache_path:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps({"content": content, "usage": usage, "sid": raw.get("sid", "")}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                return AgentResponse(parse_json_content(content), usage, raw.get("sid", ""), False)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(2**attempt)
                    continue
                break
        raise SparkError(f"Spark request failed after retries: {last_error}")

