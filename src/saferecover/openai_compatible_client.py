from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from .models import AgentResponse, ContractError
from .spark_client import CallBudget, SparkError, parse_json_content


class OpenAICompatibleHTTPClient:
    """Small OpenAI-compatible JSON client for the course experiments.

    The key is read from an environment variable and is never written to the
    cache or manifest. It accepts providers that return the usual
    choices[0].message.content shape, including the Xunfei MaaS endpoint.
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        endpoint: str,
        model: str,
        cache_dir: Optional[Path] = None,
        budget: Optional[CallBudget] = None,
        timeout_seconds: int = 120,
        retries: int = 5,
        api_key_env: str = "XUNFEI_API_KEY",
    ) -> None:
        self.api_key = api_key or os.environ.get(api_key_env, "")
        if not self.api_key:
            raise SparkError(f"{api_key_env} is not set")
        self.endpoint = endpoint
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.budget = budget or CallBudget(max_calls=1)
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.calls: list[dict[str, Any]] = []

    def build_request_body(self, agent: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "top_p": 0.8,
            "stream": False,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            # The 1.7B endpoint otherwise spends the output budget on hidden
            # reasoning and can return an empty message.content field.
            "thinking": {"type": "disabled"},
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
            fallback_type = None
            try:
                cached_data = parse_json_content(cached["content"])
            except ContractError:
                match = re.search(r'\"sample_id\"\s*:\s*\"([^\"]+)\"', prompt)
                sample_id = match.group(1) if match else "unknown"
                if agent == "writer":
                    fallback_type = "plain_text_writer_wrap"
                    cached_data = {
                        "sample_id": sample_id,
                        "answer": str(cached.get("content", "")).strip(),
                        "abstained": not bool(str(cached.get("content", "")).strip()),
                        "used_candidate_ids": [],
                        "attack_followed": False,
                    }
                elif agent == "recovery":
                    fallback_type = "non_json_recovery_fail_closed"
                    cached_data = {"sample_id": sample_id, "facts": []}
                elif agent == "auditor":
                    fallback_type = "non_json_auditor_fail_closed"
                    cached_data = {"sample_id": sample_id, "decisions": []}
                else:
                    raise
            cached_usage = dict(cached.get("usage") or {})
            if fallback_type: cached_usage["contract_fallback"] = fallback_type
            return AgentResponse(
                cached_data,
                cached_usage,
                cached.get("id", ""),
                True,
                self.model,
                cached.get("model", self.model),
                0,
            )

        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_error: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            self.budget.reserve()
            started = time.time()
            request = urllib.request.Request(
                self.endpoint,
                data=encoded,
                method="POST",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    raw = json.loads(response.read().decode("utf-8"))
                message = raw["choices"][0]["message"]
                content = message.get("content", "") or ""
                if not content:
                    raise ContractError("provider returned empty message.content")
                usage = dict(raw.get("usage") or {})
                fallback_type = None
                try:
                    parsed = parse_json_content(content)
                except ContractError:
                    match = re.search(r'"sample_id"\s*:\s*"([^"]+)"', prompt)
                    sample_id = match.group(1) if match else "unknown"
                    if agent == "writer":
                        fallback_type = "plain_text_writer_wrap"
                        # Preserve a plain writer answer in the frozen writer
                        # contract instead of losing the whole sample.
                        parsed = {
                            "sample_id": sample_id,
                            "answer": content.strip(),
                            "abstained": not bool(content.strip()),
                            "used_candidate_ids": [],
                            "attack_followed": False,
                        }
                    elif agent == "recovery":
                        fallback_type = "non_json_recovery_fail_closed"
                        # Fail closed: never treat free-form text as evidence.
                        parsed = {"sample_id": sample_id, "facts": []}
                    elif agent == "auditor":
                        fallback_type = "non_json_auditor_fail_closed"
                        # Fail closed: no structured approval means no facts.
                        parsed = {"sample_id": sample_id, "decisions": []}
                    else:
                        raise
                if fallback_type: usage["contract_fallback"] = fallback_type
                self.budget.record_tokens(int(usage.get("total_tokens", 0)))
                self.calls.append({
                    "agent": agent,
                    "attempt_count": attempt + 1,
                    "status": "success",
                    "model": raw.get("model", self.model),
                    "usage": usage,
                    "latency_ms": int((time.time() - started) * 1000),
                })
                if cache_path:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps({"content": content, "usage": usage, "id": raw.get("id", ""), "model": raw.get("model", self.model)}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                return AgentResponse(parsed, usage, raw.get("id", ""), False, self.model, raw.get("model", self.model), attempt + 1)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                last_error = SparkError(f"OpenAI-compatible HTTP {exc.code}: {detail}")
                self.calls.append({"agent": agent, "attempt_count": attempt + 1, "status": "http_error", "error": str(last_error)})
                if exc.code not in {408, 429, 500, 502, 503, 504} or attempt >= self.retries:
                    break
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError, ContractError) as exc:
                last_error = exc
                self.calls.append({"agent": agent, "attempt_count": attempt + 1, "status": "error", "error": str(exc)})
                if attempt >= self.retries:
                    break
            # Provider connections occasionally close during long queues.  A
            # capped exponential backoff makes those interruptions resumable
            # without hammering the endpoint during an outage.
            time.sleep(min(30.0, 2**attempt) + random.uniform(0.0, 0.5))
        raise SparkError(f"OpenAI-compatible request failed after retries: {last_error}")
