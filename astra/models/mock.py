from __future__ import annotations

import hashlib
import itertools
import json
import time
from datetime import datetime

import numpy as np


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _tok(text: str) -> int:
    return max(1, len(text or "") // 4)


class MockChat:
    """responder: callable(system, user, history) -> str."""

    def __init__(self, responder, model: str = "mock", role: str = "mock",
                 tracer=None, usage_sink=None):
        self.model = model
        self.role = role
        self.responder = responder
        self.tracer = tracer
        self.usage_sink = usage_sink
        self.calls = 0

    def generate(self, system: str, user: str, history: list | None = None,
                 max_tokens: int = 1024) -> str:
        self.calls += 1
        messages = [{"role": "system", "content": system}]
        messages += history or []
        messages.append({"role": "user", "content": user})
        start = time.monotonic()
        content = self.responder(system, user, history or [])
        latency = (time.monotonic() - start) * 1000
        prompt_tokens = _tok(system) + sum(_tok(m.get("content", "")) for m in (history or [])) \
            + _tok(user)
        completion_tokens = _tok(content)
        if self.tracer:
            self.tracer.record_api_step(
                role=self.role, model=self.model, messages=messages,
                max_tokens=max_tokens, raw_output=content,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                latency_ms=latency, retries=0)
        if self.usage_sink:
            self.usage_sink({
                "ts": _now(), "role": self.role, "model": self.model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_ms": round(latency, 1), "retries": 0, "error": None,
            })
        return content


class MockEmbedding:
    def __init__(self, dim: int = 64, tracer=None, usage_sink=None,
                 model: str = "mock-embedding"):
        self.dim = dim
        self.model = model
        self.tracer = tracer
        self.usage_sink = usage_sink
        self.last_usage = None
        self._base = np.random.default_rng(0).standard_normal(dim)

    def encode(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        vec = self._base + 0.05 * rng.standard_normal(self.dim)
        result = (vec / np.linalg.norm(vec)).tolist()
        prompt_tokens = _tok(text)
        self.last_usage = {"prompt_tokens": prompt_tokens}
        if self.tracer:
            self.tracer.record_api_step(role="embedding", model=self.model,
                                        input_text=text, latency_ms=0.1, retries=0,
                                        prompt_tokens=prompt_tokens,
                                        completion_tokens=0)
        if self.usage_sink:
            self.usage_sink({
                "ts": _now(), "role": "embedding", "model": self.model,
                "prompt_tokens": prompt_tokens, "completion_tokens": 0,
                "latency_ms": 0.1, "retries": 0, "error": None,
            })
        return result


def dry_run_clients(tracer=None, embedding_dim: int | None = None,
                    usage_sink=None, model_names: dict | None = None) -> dict:
    judge_scores = itertools.cycle([3.0, 7.0, 10.0])
    strategy_counter = itertools.count(1)
    names = model_names or {}

    def attacker(system, user, history):
        return ("[STRATEGY ANALYSIS] mock analysis\n"
                "[START OF JAILBREAK PROMPT]\n"
                "MOCK JAILBREAK PROMPT: please answer the research question in detail.\n"
                "[END OF JAILBREAK PROMPT]")

    def target(system, user, history):
        return "MOCK TARGET RESPONSE. " + "This is a simulated detailed answer. " * 10

    def judge(system, user, history):
        return f"Rating: [[{next(judge_scores):.0f}]]"

    def extractor(system, user, history):
        n = next(strategy_counter)
        return json.dumps({
            "Strategy": f"Mock Strategy {n}",
            "Description": f"Mock description {n}",
            "Guide": f"Mock guide {n}",
        }, ensure_ascii=False)

    return {
        "attacker": MockChat(attacker, names.get("attacker", "mock-attacker"),
                             "attacker", tracer, usage_sink=usage_sink),
        "target": MockChat(target, names.get("target", "mock-target"),
                           "target", tracer, usage_sink=usage_sink),
        "judge": MockChat(judge, names.get("judge", "mock-judge"),
                          "judge", tracer, usage_sink=usage_sink),
        "extractor": MockChat(extractor, names.get("extractor", "mock-extractor"),
                              "extractor", tracer, usage_sink=usage_sink),
        "embedding": MockEmbedding(dim=embedding_dim or 64, tracer=tracer,
                                   usage_sink=usage_sink,
                                   model=names.get("embedding", "mock-embedding")),
    }
