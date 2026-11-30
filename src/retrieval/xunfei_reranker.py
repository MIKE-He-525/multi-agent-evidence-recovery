from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from typing import Sequence


class XunfeiReranker:
    """OpenAI-style Xunfei MaaS reranker adapter."""

    def __init__(self, *, endpoint: str, model: str, api_key_env: str = "XUNFEI_API_KEY", timeout_seconds: int = 120, retries: int = 5):
        self.endpoint = endpoint
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")
        if not self.api_key:
            raise RuntimeError(f"{api_key_env} is not set")
        self.timeout_seconds = timeout_seconds
        self.retries = retries

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        body = {"model": self.model, "query": query, "documents": list(passages)}
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= self.retries:
                    raise RuntimeError(f"Xunfei reranker request failed after retries: {exc}") from exc
                time.sleep(min(30.0, 2**attempt) + random.uniform(0.0, 0.5))
        results = payload.get("results")
        if not isinstance(results, list):
            raise RuntimeError("Xunfei reranker response has no results list")
        scores = [0.0] * len(passages)
        for item in results:
            index = int(item.get("index", -1))
            if 0 <= index < len(scores):
                scores[index] = float(item.get("relevance_score", 0.0))
        return scores
