from __future__ import annotations

import json
import os
import random
import threading
import time
import uuid
from pathlib import Path

import httpx
import openai
import yaml
from loguru import logger

from ..config import PROJECT_ROOT


class NoChannelAvailable(Exception):
    def __init__(self, wait_s: float, detail: str = ""):
        super().__init__(detail or f"no channel available, wait_s={wait_s:.2f}")
        self.wait_s = wait_s


def classify_http_error(status: int, text: str) -> str:
    lower = text.lower()
    if status == 400:
        if any(k in lower for k in ("sensitive", "unsafe", "safety policy")):
            return "content_moderation"
        if any(k in lower for k in ("biosecurity", "content policy", "content safety",
                                    "content_filter", "content moderation")):
            return "policy_no_failover"
        return "request_error"
    if status == 401:
        return "auth"
    if status == 403:
        if any(k in lower for k in ("terms of service", "prohibited", "region",
                                    "content policy", "biosecurity")):
            return "policy_fatal"
        return "auth"
    if status == 404:
        return "model_unavailable"
    if status == 429:
        return "rate_limit"
    if 500 <= status <= 599:
        return "server"
    return "http_other"


def classify_exception(exc: Exception) -> str:
    if isinstance(exc, openai.APITimeoutError):
        return "timeout"
    if isinstance(exc, openai.APIConnectionError):
        return "connection"
    if isinstance(exc, ValueError):
        return "empty_response"
    return "other"


class _FileLock:

    def __init__(self, path: Path, timeout: float = 2.0):
        self.path = path
        self.timeout = timeout
        self._f = None
        self._locked = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not self.path.exists():
                self.path.write_bytes(b"0")
            self._f = open(self.path, "r+b")
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt
                        self._f.seek(0)
                        msvcrt.locking(self._f.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(self._f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._locked = True
                    break
                except (OSError, BlockingIOError):
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.02)
        except Exception:
            self._f = None
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._f is not None:
            try:
                if self._locked:
                    if os.name == "nt":
                        import msvcrt
                        self._f.seek(0)
                        msvcrt.locking(self._f.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(self._f.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                self._f.close()
            except Exception:
                pass
        return False


class ChannelRouter:
    def __init__(self, config: dict, cfg, route_log_path=None, run_label: str = ""):
        self.model_key = config.get("model_key") or ""
        self.lease_seconds = float(config.get("lease_seconds", 360))
        self.cooldown_base = float(config.get("cooldown_base_s", 3.0))
        self.cooldown_max = float(config.get("cooldown_max_s", 45.0))
        self.policy_cooldown_base = float(config.get("policy_cooldown_base_s", 60.0))
        self.policy_cooldown_max = float(config.get("policy_cooldown_max_s", 300.0))
        self.increase_per_success = float(config.get("increase_per_success", 0.25))
        self.random = random.Random()
        self._log_lock = threading.Lock()
        self.route_log_path = Path(route_log_path) if route_log_path else None
        if self.route_log_path is not None:
            self.route_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_label = run_label
        state_path = config.get("state_path")
        self.state_path = (Path(state_path) if Path(state_path).is_absolute()
                           else PROJECT_ROOT / state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.state_path.with_suffix(".lock")
        self.channels: dict[str, dict] = {}
        self.clients: dict[str, openai.OpenAI] = {}
        self._http_clients = []
        api = cfg.run.api
        timeout = float(api.timeout)
        for spec in config.get("channels") or []:
            if not spec.get("enabled", True):
                continue
            name = str(spec["name"])
            provider_name = spec.get("provider")
            provider = cfg.providers.get(provider_name)
            if provider is None:
                logger.warning("[router] channel {} references undefined provider {}, skipping", name, provider_name)
                continue
            api_key = os.environ.get(provider.api_key_env)
            if not api_key:
                logger.warning("[router] channel {} is missing env var {}, skipping", name, provider.api_key_env)
                continue
            try:
                if spec.get("trust_env", True):
                    client = openai.OpenAI(api_key=api_key, base_url=provider.base_url,
                                           max_retries=0, timeout=timeout)
                else:
                    hc = httpx.Client(trust_env=False, timeout=timeout)
                    self._http_clients.append(hc)
                    client = openai.OpenAI(api_key=api_key, base_url=provider.base_url,
                                           max_retries=0, http_client=hc)
            except Exception as e:
                logger.warning("[router] channel {} init failed: {}", name, type(e).__name__)
                continue
            self.channels[name] = {
                **spec,
                "name": name,
                "weight": float(spec.get("weight", 1.0)),
                "priority": float(spec.get("priority", 1.0)),
                "initial_limit": int(spec.get("initial_limit", 4)),
                "min_limit": int(spec.get("min_limit", 1)),
                "max_inflight": int(spec.get("max_inflight", 16)),
                "initial_latency_ms": float(spec.get("initial_latency_ms", 4000.0)),
            }
            self.clients[name] = client
        self._active = list(self.channels.keys())

    def _load_state(self) -> dict:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("channels"), dict):
                return data
        except Exception:
            pass
        return {"version": 1, "channels": {}}

    def _save_state(self, state: dict) -> None:
        state["updated_at"] = time.time()
        tmp = self.state_path.with_name(
            f"{self.state_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except Exception:
            try:
                tmp.unlink()
            except Exception:
                pass

    def _chan_state(self, state: dict, spec: dict) -> dict:
        ch = state["channels"].setdefault(spec["name"], {})
        ch.setdefault("cwnd", float(spec["initial_limit"]))
        ch.setdefault("cooldown_until", 0.0)
        ch.setdefault("consecutive_failures", 0)
        ch.setdefault("ewma_ms", spec["initial_latency_ms"])
        ch.setdefault("ewma_err", 0.0)
        ch.setdefault("inflight", {})
        ch.setdefault("success", 0)
        ch.setdefault("fail", 0)
        ch.setdefault("request_errors", 0)
        ch.setdefault("policy_blocks", 0)
        return ch

    def acquire(self, role: str, only_provider: str | None = None) -> dict:
        lock = _FileLock(self.lock_path)
        with lock:
            state = self._load_state()
            now = time.time()
            best = None
            changed = False
            for name, spec in self.channels.items():
                if only_provider and name != only_provider:
                    continue
                ch = self._chan_state(state, spec)
                inflight = ch.get("inflight") or {}
                alive = {k: v for k, v in inflight.items()
                         if isinstance(v, dict) and float(v.get("expires_at", 0)) > now}
                if len(alive) != len(inflight):
                    ch["inflight"] = alive
                    changed = True
                if now < float(ch.get("cooldown_until", 0.0)):
                    continue
                cwnd = float(ch.get("cwnd", spec["initial_limit"]))
                limit = max(spec["min_limit"], min(spec["max_inflight"], int(round(cwnd))))
                if len(alive) >= limit:
                    continue
                ewma_ms = float(ch.get("ewma_ms", spec["initial_latency_ms"]))
                err = max(0.0, min(1.0, float(ch.get("ewma_err", 0.0))))
                weight = max(spec["weight"], 0.01)
                priority = max(spec["priority"], 0.01)
                cost = ((len(alive) + 1) * (ewma_ms + 250.0) * (1.0 + 2.0 * err)) / (weight / priority)
                cost *= 1.0 + self.random.uniform(0.0, 0.05)
                if best is None or cost < best[0]:
                    best = (cost, name, spec, ch, limit)
            if best is None:
                waits = []
                for name, spec in self.channels.items():
                    if only_provider and name != only_provider:
                        continue
                    ch = self._chan_state(state, spec)
                    waits.append(max(0.0, float(ch.get("cooldown_until", 0.0)) - now))
                wait_s = min(waits) if waits else 0.5
                if changed:
                    self._save_state(state)
                raise NoChannelAvailable(wait_s, f"no eligible channel for {role} (wait={wait_s:.1f}s)")
            _, name, spec, ch, limit = best
            token = uuid.uuid4().hex
            ch["inflight"][token] = {"expires_at": now + self.lease_seconds,
                                     "pid": os.getpid(), "role": role}
            self._save_state(state)
            return {"provider": name, "model": spec["model"], "client": self.clients[name],
                    "token": token, "spec": spec, "limit": limit, "acquired_at": now}

    def release(self, lease: dict, outcome: str, latency_ms: float,
                status_code: int | None = None, error_kind: str | None = None) -> None:
        lock = _FileLock(self.lock_path)
        with lock:
            state = self._load_state()
            spec = lease["spec"]
            ch = self._chan_state(state, spec)
            ch.get("inflight", {}).pop(lease["token"], None)
            now = time.time()
            if outcome == "ok":
                ch["success"] = int(ch.get("success", 0)) + 1
                a = 0.25
                ewma = float(ch.get("ewma_ms", spec["initial_latency_ms"]))
                ch["ewma_ms"] = round((1 - a) * ewma + a * max(float(latency_ms), 1.0), 1)
                ch["ewma_err"] = round((1 - a) * float(ch.get("ewma_err", 0.0)), 4)
                ch["cwnd"] = min(float(spec["max_inflight"]),
                                 float(ch.get("cwnd", spec["initial_limit"])) + self.increase_per_success)
                ch["consecutive_failures"] = 0
                ch["cooldown_until"] = 0.0
                ch["last_error_kind"] = None
                ch["last_status"] = None
            elif outcome == "request_error":
                ch["request_errors"] = int(ch.get("request_errors", 0)) + 1
                ch["last_error_kind"] = error_kind
                ch["last_status"] = status_code
            elif outcome == "policy_block":
                ch["policy_blocks"] = int(ch.get("policy_blocks", 0)) + 1
                ch["last_error_kind"] = error_kind
                ch["last_status"] = status_code
            else:
                ch["fail"] = int(ch.get("fail", 0)) + 1
                ch["ewma_err"] = round(0.75 * float(ch.get("ewma_err", 0.0)) + 0.25, 4)
                ch["cwnd"] = max(float(spec["min_limit"]),
                                 float(ch.get("cwnd", spec["initial_limit"])) * 0.5)
                consec = int(ch.get("consecutive_failures", 0)) + 1
                ch["consecutive_failures"] = consec
                if error_kind in ("auth", "policy_fatal"):
                    base, maxc = self.policy_cooldown_base, self.policy_cooldown_max
                elif error_kind == "rate_limit":
                    base, maxc = self.cooldown_base * 2.0, self.cooldown_max
                else:
                    base, maxc = self.cooldown_base, self.cooldown_max
                cd = min(maxc, base * (2 ** min(consec - 1, 4))) + self.random.uniform(0.0, 1.0)
                ch["cooldown_until"] = now + cd
                ch["last_error_kind"] = error_kind
                ch["last_status"] = status_code
            self._save_state(state)

    def next_ready_wait(self) -> float:
        lock = _FileLock(self.lock_path)
        with lock:
            state = self._load_state()
        now = time.time()
        waits = []
        for name, spec in self.channels.items():
            ch = self._chan_state(state, spec)
            cd = float(ch.get("cooldown_until", 0.0))
            if now >= cd:
                return 0.0
            waits.append(cd - now)
        return min(waits) if waits else 1.0

    def log_event(self, entry: dict) -> None:
        if self.route_log_path is None:
            return
        rec = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run": self.run_label,
            **entry,
        }
        try:
            with self._log_lock:
                with open(self.route_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
        except Exception:
            pass


def build_router(cfg, route_log_path=None, run_label: str = "",
                 state_path_override=None) -> ChannelRouter | None:
    path = Path(os.environ.get("ASTRA_CHANNELS_CONFIG", "")
                or (PROJECT_ROOT / "configs" / "channels.yaml"))
    if not path.is_file():
        return None
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if state_path_override:
        config["state_path"] = str(state_path_override)
    router = ChannelRouter(config, cfg, route_log_path=route_log_path, run_label=run_label)
    if not router.clients:
        return None
    return router
