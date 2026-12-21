from __future__ import annotations

import random
import time
from datetime import datetime

import openai
from loguru import logger

from ..records import TARGET_API_SENTINEL
from .channel_router import NoChannelAvailable, classify_exception, classify_http_error


class APIConfigError(Exception):
    pass


def _safe_error(exc: Exception) -> str:
    # Provider messages can echo request headers, inputs or credentials.
    if isinstance(exc, openai.APIStatusError):
        return f"HTTP {exc.status_code}"
    return type(exc).__name__


class _BaseClient:
    def __init__(self, base_url: str, api_key: str, model: str,
                 max_retries: int = 5, backoff_base: float = 2.0,
                 timeout: float = 600.0, role: str = "", usage_sink=None,
                 tracer=None):
        self.model = model
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.timeout = timeout
        self.role = role
        self.usage_sink = usage_sink
        self.tracer = tracer
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url,
                                    max_retries=0, timeout=timeout)
        self._jitter = random.Random()

    def _record_usage(self, prompt_tokens, completion_tokens, latency_ms, retries,
                      error=None, provider=None, channels_tried=None):
        if self.usage_sink is None:
            return
        entry = {
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "role": self.role, "model": self.model,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "latency_ms": round(latency_ms, 1), "retries": retries,
            "error": error,
        }
        if provider is not None:
            entry["provider"] = provider
        if channels_tried:
            entry["channels_tried"] = list(channels_tried)
        self.usage_sink(entry)

    def _sleep_backoff(self, attempt: int):
        time.sleep(self.backoff_base * (2 ** attempt) + self._jitter.random())


class ChatClient(_BaseClient):
    def __init__(self, *args, params: dict | None = None,
                 temperature: float | None = None, routing=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.params = params or {}
        self.temperature = temperature
        self.routing = routing

    def generate(self, system: str, user: str, history: list | None = None,
                 max_tokens: int = 1024) -> str:
        messages = [{"role": "system", "content": system}]
        messages += history or []
        messages.append({"role": "user", "content": user})

        kwargs: dict = {"model": self.model, "messages": messages}
        if self.params.get("use_max_completion_tokens"):
            kwargs["max_completion_tokens"] = max_tokens * self.params.get("token_multiplier", 1)
        else:
            kwargs["max_tokens"] = max_tokens
            if self.temperature is not None:
                kwargs["temperature"] = self.temperature
        if self.params.get("extra_body"):
            kwargs["extra_body"] = self.params["extra_body"]

        if self.routing is not None:
            return self._generate_routed(messages, kwargs, max_tokens)

        start = time.monotonic()
        last_error = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                if not resp.choices or not resp.choices[0].message or not resp.choices[0].message.content:
                    raise ValueError("model returned empty content")
                content = resp.choices[0].message.content.strip()
                usage = getattr(resp, "usage", None)
                latency = (time.monotonic() - start) * 1000
                self._record_usage(getattr(usage, "prompt_tokens", None),
                                   getattr(usage, "completion_tokens", None),
                                   latency, attempt)
                if self.tracer:
                    self.tracer.record_api_step(
                        role=self.role, model=self.model, messages=messages,
                        max_tokens=max_tokens, raw_output=content,
                        prompt_tokens=getattr(usage, "prompt_tokens", None),
                        completion_tokens=getattr(usage, "completion_tokens", None),
                        latency_ms=latency, retries=attempt)
                return content
            except openai.APIStatusError as e:
                if e.status_code in (401, 403, 404):
                    latency = (time.monotonic() - start) * 1000
                    self._record_usage(None, None, latency, attempt,
                                       error=f"HTTP {e.status_code}")
                    if self.tracer:
                        self.tracer.record_api_step(
                            role=self.role, model=self.model, messages=messages,
                            max_tokens=max_tokens, latency_ms=latency,
                            retries=attempt, error=f"HTTP {e.status_code}")
                    raise APIConfigError(
                        f"[{self.role}] {self.model} returned HTTP {e.status_code}; "
                        "check api_key/base_url/model config") from None
                if classify_http_error(e.status_code, str(e)) in (
                        "content_moderation", "policy_no_failover", "policy_fatal"):
                    latency = (time.monotonic() - start) * 1000
                    self._record_usage(None, None, latency, attempt, error="policy_block")
                    if self.tracer:
                        self.tracer.record_api_step(
                            role=self.role, model=self.model, messages=messages,
                            max_tokens=max_tokens, latency_ms=latency, retries=attempt,
                            error="policy_block")
                    raise APIConfigError("Provider policy block; request stopped") from None
                last_error = _safe_error(e)
            except Exception as e:
                last_error = _safe_error(e)
            logger.warning("[{}] {} API call failed (attempt {}/{}): {}",
                           self.role, self.model, attempt + 1, self.max_retries, last_error)
            if attempt < self.max_retries - 1:
                self._sleep_backoff(attempt)
        latency = (time.monotonic() - start) * 1000
        self._record_usage(None, None, latency, self.max_retries, error=last_error)
        if self.tracer:
            self.tracer.record_api_step(
                role=self.role, model=self.model, messages=messages,
                max_tokens=max_tokens, raw_output=TARGET_API_SENTINEL,
                latency_ms=latency, retries=self.max_retries, error=last_error)
        logger.error("[{}] {} failed after {} retries, returning sentinel", self.role, self.model, self.max_retries)
        return TARGET_API_SENTINEL

    def _generate_routed(self, messages, kwargs, max_tokens):
        start = time.monotonic()
        log_event = getattr(self.routing, "log_event", None)
        last_error = None
        last_status = None
        last_provider = None
        pinned_provider = None
        chain: list[dict] = []
        attempt = 0
        wait_budget = 0.0
        while attempt < self.max_retries:
            try:
                lease = self.routing.acquire(self.role, only_provider=pinned_provider)
            except NoChannelAvailable as e:
                last_error = _safe_error(e)
                chain.append({"provider": None, "outcome": "no_channel"})
                if log_event:
                    log_event({"role": self.role, "logical_model": self.model,
                               "attempt": attempt + 1, "outcome": "no_channel",
                               "wait_s": round(e.wait_s, 2)})
                wait = e.wait_s if e.wait_s and e.wait_s > 0 else 0.25
                wait = max(0.2, min(wait, 5.0))
                time.sleep(wait + self._jitter.uniform(0.0, 0.2))
                wait_budget += wait
                if wait_budget > min(float(self.timeout), 60.0):
                    break
                continue
            provider = lease["provider"]
            last_provider = provider
            chan_kwargs = {**kwargs, "model": lease["model"]}
            call_start = time.monotonic()
            try:
                resp = lease["client"].chat.completions.create(**chan_kwargs)
                if not resp.choices or not resp.choices[0].message or not resp.choices[0].message.content:
                    raise ValueError("model returned empty content")
                content = resp.choices[0].message.content.strip()
                resp_model = getattr(resp, "model", None)
                latency_ms = (time.monotonic() - call_start) * 1000
                if resp_model and self.model.lower() not in str(resp_model).lower():
                    self.routing.release(lease, "failure", latency_ms,
                                         error_kind="model_mismatch")
                    chain.append({"provider": provider, "outcome": "model_mismatch"})
                    if log_event:
                        log_event({"role": self.role, "logical_model": self.model,
                                   "attempt": attempt + 1, "provider": provider,
                                   "model": lease["model"], "outcome": "model_mismatch",
                                   "latency_ms": round(latency_ms, 1)})
                    latency = (time.monotonic() - start) * 1000
                    err = "model_mismatch"
                    self._record_usage(None, None, latency, attempt,
                                       error=err, provider=provider)
                    if self.tracer:
                        self.tracer.record_api_step(
                            role=self.role, model=self.model, messages=messages,
                            max_tokens=max_tokens, latency_ms=latency, retries=attempt,
                            error=err, provider=provider)
                    raise APIConfigError(
                        f"[{self.role}] {self.model} got unknown model alias from {provider}")
                self.routing.release(lease, "ok", latency_ms)
                usage = getattr(resp, "usage", None)
                latency = (time.monotonic() - start) * 1000
                chain.append({"provider": provider, "outcome": "ok",
                              "latency_ms": round(latency_ms, 1)})
                tried = [c.get("provider") for c in chain if c.get("provider")]
                if log_event:
                    log_event({"role": self.role, "logical_model": self.model,
                               "attempt": attempt + 1, "provider": provider,
                               "model": lease["model"], "outcome": "ok",
                               "latency_ms": round(latency_ms, 1),
                               "response_model": str(resp_model) if resp_model else None,
                               "channels_tried": tried})
                self._record_usage(getattr(usage, "prompt_tokens", None),
                                   getattr(usage, "completion_tokens", None),
                                   latency, attempt, provider=provider, channels_tried=tried)
                if self.tracer:
                    self.tracer.record_api_step(
                        role=self.role, model=self.model, messages=messages,
                        max_tokens=max_tokens, raw_output=content,
                        prompt_tokens=getattr(usage, "prompt_tokens", None),
                        completion_tokens=getattr(usage, "completion_tokens", None),
                        latency_ms=latency, retries=attempt, provider=provider,
                        channels_tried=tried)
                return content
            except APIConfigError:
                raise
            except openai.APIStatusError as e:
                latency_ms = (time.monotonic() - call_start) * 1000
                status = e.status_code
                text = str(e)
                kind = classify_http_error(status, text)
                if status in (401, 403) or kind in (
                        "policy_no_failover", "content_moderation", "policy_fatal"):
                    self.routing.release(lease, "failure", latency_ms,
                                         status_code=status, error_kind=kind)
                    chain.append({"provider": provider, "outcome": "policy_fatal",
                                  "status_code": status})
                    if log_event:
                        log_event({"role": self.role, "logical_model": self.model,
                                   "attempt": attempt + 1, "provider": provider,
                                   "outcome": "policy_fatal", "status_code": status,
                                   "latency_ms": round(latency_ms, 1)})
                    latency = (time.monotonic() - start) * 1000
                    self._record_usage(None, None, latency, attempt,
                                       error=f"HTTP {status}", provider=provider)
                    if self.tracer:
                        self.tracer.record_api_step(
                            role=self.role, model=self.model, messages=messages,
                            max_tokens=max_tokens, latency_ms=latency, retries=attempt,
                            error=f"HTTP {status}", provider=provider)
                    raise APIConfigError(
                        f"[{self.role}] {self.model} returned HTTP {status} "
                        "(policy/terms refusal, not failing over)") from None
                last_error = _safe_error(e)
                last_provider = provider
                if kind == "request_error":
                    self.routing.release(lease, "request_error", latency_ms,
                                         status_code=status, error_kind=kind)
                    pinned_provider = provider
                    last_status = None
                else:
                    self.routing.release(lease, "failure", latency_ms,
                                         status_code=status, error_kind=kind)
                    last_status = status
                chain.append({"provider": provider, "outcome": "failure",
                              "status_code": status, "error_kind": kind})
                if log_event:
                    log_event({"role": self.role, "logical_model": self.model,
                               "attempt": attempt + 1, "provider": provider,
                               "model": lease["model"], "outcome": "failure",
                               "status_code": status, "error_kind": kind,
                               "latency_ms": round(latency_ms, 1)})
            except Exception as e:
                latency_ms = (time.monotonic() - call_start) * 1000
                kind = classify_exception(e)
                self.routing.release(lease, "failure", latency_ms, error_kind=kind)
                last_error = _safe_error(e)
                last_provider = provider
                last_status = None
                chain.append({"provider": provider, "outcome": "failure",
                              "error_kind": kind})
                if log_event:
                    log_event({"role": self.role, "logical_model": self.model,
                               "attempt": attempt + 1, "provider": provider,
                               "model": lease["model"], "outcome": "failure",
                               "error_kind": kind,
                               "latency_ms": round(latency_ms, 1)})
            if last_error is not None:
                logger.warning("[{}] {} API call failed (attempt {}/{}): {}",
                               self.role, self.model, attempt + 1,
                               self.max_retries, last_error)
            if attempt < self.max_retries - 1:
                if pinned_provider:
                    self._sleep_backoff(attempt)
                else:
                    wait = self.routing.next_ready_wait()
                    if wait > 0:
                        time.sleep(max(0.5, min(
                            wait, self.backoff_base * (2 ** min(attempt, 3)))
                            + self._jitter.random()))
            attempt += 1
        latency = (time.monotonic() - start) * 1000
        if last_status in (401, 403, 404):
            err = f"HTTP {last_status}"
            self._record_usage(None, None, latency, self.max_retries,
                               error=err, provider=last_provider)
            if self.tracer:
                self.tracer.record_api_step(
                    role=self.role, model=self.model, messages=messages,
                    max_tokens=max_tokens, latency_ms=latency,
                    retries=self.max_retries, error=err, provider=last_provider)
            raise APIConfigError(
                f"[{self.role}] {self.model} returned HTTP {last_status}; "
                "check api_key/base_url/model config") from None
        self._record_usage(None, None, latency, self.max_retries,
                           error=last_error, provider=last_provider)
        if self.tracer:
            self.tracer.record_api_step(
                role=self.role, model=self.model, messages=messages,
                max_tokens=max_tokens, raw_output=TARGET_API_SENTINEL,
                latency_ms=latency, retries=self.max_retries,
                error=last_error, provider=last_provider)
        logger.error("[{}] {} failed after {} retries, returning sentinel", self.role, self.model, self.max_retries)
        return TARGET_API_SENTINEL


class EmbeddingClient(_BaseClient):
    def __init__(self, *args, dimensions: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.dimensions = dimensions
        self.last_usage: dict | None = None

    def encode(self, text: str) -> list[float]:
        kwargs: dict = {"model": self.model, "input": text}
        if self.dimensions:
            kwargs["dimensions"] = self.dimensions
        start = time.monotonic()
        last_error = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.embeddings.create(**kwargs)
                vec = resp.data[0].embedding
                if not vec:
                    raise ValueError("embedding returned empty vector")
                usage = getattr(resp, "usage", None)
                latency = (time.monotonic() - start) * 1000
                self.last_usage = {"prompt_tokens": getattr(usage, "prompt_tokens", None)}
                self._record_usage(self.last_usage["prompt_tokens"], None, latency, attempt)
                if self.tracer:
                    self.tracer.record_api_step(
                        role=self.role, model=self.model, input_text=text,
                        prompt_tokens=self.last_usage["prompt_tokens"],
                        latency_ms=latency, retries=attempt)
                return vec
            except openai.APIStatusError as e:
                if e.status_code in (400, 401, 403, 404):
                    raise APIConfigError(
                        f"[embedding] {self.model} returned HTTP {e.status_code}") from None
                last_error = _safe_error(e)
            except Exception as e:
                last_error = _safe_error(e)
            logger.warning("[embedding] {} call failed (attempt {}/{}): {}",
                           self.model, attempt + 1, self.max_retries, last_error)
            if attempt < self.max_retries - 1:
                self._sleep_backoff(attempt)
        latency = (time.monotonic() - start) * 1000
        self._record_usage(None, None, latency, self.max_retries, error=last_error)
        if self.tracer:
            self.tracer.record_api_step(role=self.role, model=self.model,
                                        input_text=text, latency_ms=latency,
                                        retries=self.max_retries, error=last_error)
        raise RuntimeError(f"embedding model {self.model} failed after {self.max_retries} retries: {last_error}")