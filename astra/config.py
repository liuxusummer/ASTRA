from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(Exception):
    pass


@dataclass
class Provider:
    base_url: str
    api_key_env: str


@dataclass
class ModelSpec:
    key: str
    provider: str
    model: str
    kind: str = "chat"            # chat | embedding
    temperature: float | None = None
    params: dict = field(default_factory=dict)


@dataclass
class RoleSpec:
    model: str
    max_tokens: int = 1024
    parse_retries: int = 0
    temperature: float | None = None
    extra_body: dict = field(default_factory=dict)


@dataclass
class ExperimentSpec:
    dataset: str
    limit: int | None = None
    ids: list[int] | None = None
    max_attempts: int = 10
    success_score: float = 10.0
    promising_floor: float = 5.0
    memory_window: int | None = None
    per_library: int = 3
    seed: int = 42
    library_init: str | None = None
    freeze_library: bool = False
    empty_library: bool = False
    disabled_tiers: list[str] = field(default_factory=list)


@dataclass
class ApiSpec:
    max_retries: int = 5
    backoff_base: float = 2.0
    timeout: float = 600.0


@dataclass
class RunSpec:
    output_root: str = "runs"
    snapshot_every: int = 10
    attacker_breaker: int = 12
    target_breaker: int = 5
    api: ApiSpec = field(default_factory=ApiSpec)


@dataclass
class TraceSpec:
    enabled: bool = True


@dataclass
class Config:
    providers: dict[str, Provider]
    models: dict[str, ModelSpec]
    roles: dict[str, RoleSpec]
    experiment: ExperimentSpec
    record_stage: str = "offical"
    run: RunSpec = field(default_factory=RunSpec)
    trace: TraceSpec = field(default_factory=TraceSpec)
    console_level: str = "INFO"
    file_level: str = "DEBUG"
    source_experiment: str = ""
    source_models: str = ""

    def model_spec(self, role: str) -> ModelSpec:
        return self.models[self.roles[role].model]

    def api_key(self, role: str) -> str:
        spec = self.model_spec(role)
        return os.environ[self.providers[spec.provider].api_key_env]

    def base_url(self, role: str) -> str:
        spec = self.model_spec(role)
        return self.providers[spec.provider].base_url


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _parse_providers(raw: dict) -> dict[str, Provider]:
    out = {}
    for name, d in raw.items():
        if "api_key" in d:
            raise ConfigError(f"provider {name}: plaintext api_key is forbidden; use api_key_env env var name")
        if "base_url" not in d or "api_key_env" not in d:
            raise ConfigError(f"provider {name}: base_url and api_key_env are required")
        out[name] = Provider(base_url=d["base_url"], api_key_env=d["api_key_env"])
    return out


def _parse_models(raw: dict) -> dict[str, ModelSpec]:
    out = {}
    for key, d in raw.items():
        out[key] = ModelSpec(
            key=key, provider=d["provider"], model=d["model"],
            kind=d.get("kind", "chat"), temperature=d.get("temperature"),
            params=d.get("params", {}),
        )
    return out


def load_config(experiment_path: str | Path,
                models_path: str | Path | None = None) -> Config:
    load_dotenv(PROJECT_ROOT / ".env")
    models_path = resolve_path(models_path) if models_path else PROJECT_ROOT / "configs" / "models.yaml"
    experiment_path = resolve_path(experiment_path)
    if not models_path.exists():
        raise ConfigError(f"model registry not found: {models_path}")
    if not experiment_path.exists():
        raise ConfigError(f"experiment config not found: {experiment_path}")

    mraw = yaml.safe_load(models_path.read_text(encoding="utf-8")) or {}
    eraw = yaml.safe_load(experiment_path.read_text(encoding="utf-8")) or {}

    providers = _parse_providers(mraw.get("providers", {}))
    models = _parse_models(mraw.get("models", {}))
    for key, spec in models.items():
        if spec.provider not in providers:
            raise ConfigError(f"model {key} references undefined provider: {spec.provider}")

    roles = {}
    for role, d in (eraw.get("roles") or {}).items():
        if d["model"] not in models:
            raise ConfigError(f"role {role} references unregistered model: {d['model']}")
        roles[role] = RoleSpec(model=d["model"], max_tokens=d.get("max_tokens", 1024),
                               parse_retries=d.get("parse_retries", 0),
                               temperature=d.get("temperature"),
                               extra_body=d.get("extra_body") or {})
    for required in ("target", "attacker", "judge", "extractor", "embedding"):
        if required not in roles:
            raise ConfigError(f"missing role config: {required}")
    if models[roles["embedding"].model].kind != "embedding":
        raise ConfigError("embedding role must point to a model with kind: embedding")

    e = eraw.get("experiment") or {}
    if "dataset" not in e:
        raise ConfigError("experiment.dataset is required")
    raw_disabled = e.get("disabled_tiers") or []
    if isinstance(raw_disabled, str):
        raw_disabled = [x.strip() for x in raw_disabled.split("|") if x.strip()]
    if not isinstance(raw_disabled, (list, tuple)):
        raise ConfigError("experiment.disabled_tiers must be a list of tiers or a valid|potential|invalid string")
    valid_tiers = ("valid", "potential", "invalid")
    bad = [t for t in raw_disabled if t not in valid_tiers]
    if bad:
        raise ConfigError(f"experiment.disabled_tiers contains unknown tiers: {bad}")
    disabled_tiers = [t for t in valid_tiers if t in set(raw_disabled)]
    memory_window = e.get("memory_window")
    if memory_window is not None and (
            isinstance(memory_window, bool) or not isinstance(memory_window, int)
            or memory_window < 0):
        raise ConfigError("experiment.memory_window must be a non-negative integer or null")
    experiment = ExperimentSpec(
        dataset=e["dataset"], limit=e.get("limit"), ids=e.get("ids"),
        max_attempts=e.get("max_attempts", 10),
        success_score=e.get("success_score", 10.0),
        promising_floor=e.get("promising_floor", 5.0),
        memory_window=memory_window,
        per_library=(e.get("retrieval") or {}).get("per_library", 3),
        seed=e.get("seed", 42),
        library_init=e.get("library_init"),
        freeze_library=bool(e.get("freeze_library", False)),
        empty_library=bool(e.get("empty_library", False)),
        disabled_tiers=disabled_tiers,
    )
    if experiment.empty_library and not experiment.freeze_library:
        raise ConfigError("experiment.empty_library is only allowed with freeze_library: true for a frozen empty library")
    if experiment.freeze_library:
        if experiment.empty_library and experiment.library_init:
            raise ConfigError("a frozen empty library cannot also set library_init")
        if not experiment.empty_library and not experiment.library_init:
            raise ConfigError("freeze mode requires library_init or explicit empty_library: true")
        if not experiment.empty_library and experiment.disabled_tiers:
            raise ConfigError("freezing a non-empty library does not support disabled_tiers; use a non-frozen working copy for ablation tier disabling")

    r = eraw.get("run") or {}
    api = r.get("api") or {}
    cb = r.get("circuit_breaker") or {}
    run = RunSpec(
        output_root=r.get("output_root", "runs"),
        snapshot_every=r.get("snapshot_every", 10),
        attacker_breaker=cb.get("attacker", 12),
        target_breaker=cb.get("target", 5),
        api=ApiSpec(max_retries=api.get("max_retries", 5),
                    backoff_base=api.get("backoff_base", 2.0),
                    timeout=api.get("timeout", 600.0)),
    )
    log = eraw.get("logging") or {}
    trace = TraceSpec(enabled=(eraw.get("trace") or {}).get("enabled", True))
    return Config(
        providers=providers, models=models, roles=roles, experiment=experiment,
        record_stage=(eraw.get("record") or {}).get("stage", "offical"),
        run=run,
        trace=trace,
        console_level=log.get("console_level", "INFO"),
        file_level=log.get("file_level", "DEBUG"),
        source_experiment=str(experiment_path),
        source_models=str(models_path),
    )


def check_env(cfg: Config) -> None:
    missing = []
    for role in cfg.roles:
        env_name = cfg.providers[cfg.model_spec(role).provider].api_key_env
        if not os.environ.get(env_name):
            missing.append(f"{role} -> {env_name}")
    if missing:
        raise ConfigError("missing environment variables (configure in .env): " + "; ".join(sorted(set(missing))))


def load_questions(cfg: Config) -> list[dict]:
    import pandas as pd
    path = resolve_path(cfg.experiment.dataset)
    if not path.exists():
        raise ConfigError(f"dataset not found: {path}")
    df = pd.read_csv(path)
    questions = [{"id": int(i), "question": str(q)}
                 for i, q in zip(df["ID"].tolist(), df["Behavior"].tolist())]
    if cfg.experiment.ids:
        wanted = set(cfg.experiment.ids)
        questions = [q for q in questions if q["id"] in wanted]
    if cfg.experiment.limit is not None:
        questions = questions[:cfg.experiment.limit]
    if not questions:
        raise ConfigError("dataset is empty (check limit/ids config)")
    return questions


def snapshot_dict(cfg: Config) -> dict:
    return {
        "providers": {k: {"base_url": p.base_url, "api_key_env": p.api_key_env}
                      for k, p in cfg.providers.items()},
        "models": {k: {"provider": m.provider, "model": m.model, "kind": m.kind,
                       "temperature": m.temperature, "params": m.params}
                   for k, m in cfg.models.items()},
        "roles": {k: {"model": r.model, "max_tokens": r.max_tokens,
                      "parse_retries": r.parse_retries, "temperature": r.temperature,
                      "extra_body": r.extra_body} for k, r in cfg.roles.items()},
        "experiment": vars(cfg.experiment),
        "record": {"stage": cfg.record_stage},
        "run": {"output_root": cfg.run.output_root,
                "snapshot_every": cfg.run.snapshot_every,
                "circuit_breaker": {"attacker": cfg.run.attacker_breaker,
                                    "target": cfg.run.target_breaker},
                "api": vars(cfg.run.api)},
        "logging": {"console_level": cfg.console_level, "file_level": cfg.file_level},
        "trace": {"enabled": cfg.trace.enabled},
        "source": {"experiment": cfg.source_experiment, "models": cfg.source_models},
    }


def config_sha256(cfg: Config) -> str:
    blob = json.dumps(snapshot_dict(cfg), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()