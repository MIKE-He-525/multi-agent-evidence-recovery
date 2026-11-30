from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from .models import AgentResponse, ContractError
from .spark_client import CallBudget, SparkError, parse_json_content


DEFAULT_ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"


class DashScopeHTTPClient:
    """Minimal OpenAI-compatible client for Alibaba Cloud Model Studio."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = "qwen3.8-flash",
        cache_dir: Optional[Path] = None,
        budget: Optional[CallBudget] = None,
        timeout_seconds: int = 120,
        retries: int = 2,
    ) -> None:
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        if not self.api_key:
            raise SparkError("DASHSCOPE_API_KEY is not set")
        self.endpoint = endpoint
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.budget = budget or CallBudget(max_calls=1)
        self.timeout_seconds = timeout_seconds
        self.retries = retries

    def build_request_body(self, agent: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "top_p": 0.8,
            "stream": False,
            "max_tokens": max_tokens,
            "enable_thinking": False,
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
        write_cache_path = cache_path
        legacy_limit = {"recovery": 768, "auditor": 512}.get(agent)
        if legacy_limit is not None and max_tokens != legacy_limit and self.cache_dir is not None:
            legacy_body = dict(body)
            legacy_body["max_tokens"] = legacy_limit
            legacy_path = self._cache_path(legacy_body)
            if legacy_path and legacy_path.exists():
                cache_path = legacy_path
        if cache_path and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            try:
                parsed = parse_json_content(cached["content"])
            except (ContractError, json.JSONDecodeError):
                cache_path = write_cache_path
            else:
                return AgentResponse(parsed, cached.get("usage") or {}, cached.get("id", ""), True, self.model, cached.get("model", self.model), 0)

        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_error: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            self.budget.reserve()
            request = urllib.request.Request(
                self.endpoint,
                data=encoded,
                method="POST",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    raw = json.loads(response.read().decode("utf-8"))
                content = raw["choices"][0]["message"]["content"]
                usage = raw.get("usage") or {}
                parsed = parse_json_content(content)
                self.budget.record_tokens(int(usage.get("total_tokens", 0)))
                if cache_path:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps({"content": content, "usage": usage, "id": raw.get("id", ""), "model": raw.get("model", self.model)}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                return AgentResponse(parsed, usage, raw.get("id", ""), False, self.model, raw.get("model", self.model), attempt + 1)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:800]
                last_error = SparkError(f"DashScope HTTP {exc.code}: {detail}")
                if exc.code not in {429, 500, 502, 503, 504} or attempt >= self.retries:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, json.JSONDecodeError, KeyError) as exc:
                last_error = exc
                if attempt >= self.retries:
                    break
            time.sleep(2**attempt)
        raise SparkError(f"DashScope request failed after retries: {last_error}")
