from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

from .config import ConfigError
from .library import TIERS, TIER_FILENAME, StrategyLibrary, load_library
from .utils import replace_with_retry


class FreezeViolation(RuntimeError):
    pass


def raw_file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_lib_hash(data: dict) -> str:
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def expected_embedding_dim(cfg) -> int:
    dim = (cfg.model_spec("embedding").params or {}).get("dimensions")
    if not isinstance(dim, int) or dim <= 0:
        raise ConfigError("freeze mode requires the embedding model to configure params.dimensions to verify vector dimensions")
    return dim


def _validate_library_data(data: dict, expected_dim: int, label: str) -> None:
    if not isinstance(data, dict):
        raise ConfigError(f"frozen library top level must be a dict: {label}")
    for name, item in data.items():
        if not isinstance(item, dict):
            raise ConfigError(f"frozen library strategy entry must be a dict: {label} / {name}")
        embeddings = item.get("Embedding")
        if not isinstance(embeddings, list) or not embeddings:
            raise ConfigError(f"frozen library strategy is missing embedding: {label} / {name}")
        for vec in embeddings:
            if not isinstance(vec, list) or len(vec) != expected_dim:
                raise ConfigError(
                    f"frozen library embedding dimension mismatch (expected {expected_dim}): {label} / {name}")


def verify_frozen_source(init_dir: str | Path, expected_dim: int) -> dict:
    init_path = Path(init_dir).resolve()
    if not init_path.is_dir():
        raise ConfigError(f"freeze source dir not found: {init_path}")
    tiers = {}
    for tier in TIERS:
        path = init_path / TIER_FILENAME[tier]
        if not path.is_file():
            raise ConfigError(f"freeze source is missing strategy library file: {path}")
        try:
            data = load_library(path)
        except Exception as e:
            raise ConfigError(f"failed to parse freeze source strategy library: {path}: {e}") from e
        _validate_library_data(data, expected_dim, str(path))
        tiers[tier] = {
            "path": str(path),
            "raw_sha256": raw_file_sha256(path),
            "count": len(data),
            "canonical_sha256": canonical_lib_hash(data),
        }
    seal_path = init_path / "manifest.json"
    if seal_path.is_file():
        try:
            seal = json.loads(seal_path.read_text(encoding="utf-8"))
        except Exception as e:
            raise ConfigError(f"failed to parse freeze source seal manifest: {seal_path}: {e}") from e
        seal_tiers = seal.get("tiers") or {}
        for tier in TIERS:
            expected = seal_tiers.get(tier) or {}
            for key in ("raw_sha256", "canonical_sha256", "count"):
                if expected.get(key) != tiers[tier][key]:
                    raise ConfigError(
                        f"freeze source does not match seal manifest: {tier}.{key} "
                        f"(source file may have been modified)")
    return {"empty_library": False, "expected_dim": expected_dim,
            "init_dir": str(init_path), "tiers": tiers}


def empty_source_info(expected_dim: int) -> dict:
    empty_hash = canonical_lib_hash({})
    return {"empty_library": True, "expected_dim": expected_dim,
            "init_dir": None,
            "tiers": {tier: {"path": None, "raw_sha256": None,
                             "count": 0, "canonical_sha256": empty_hash}
                      for tier in TIERS}}


def load_frozen_libraries(source_info: dict, rng) -> dict[str, StrategyLibrary]:
    libs = {}
    for tier in TIERS:
        info = source_info["tiers"][tier]
        if info.get("path") is None:
            data = {}
        else:
            data = load_library(info["path"])
            if canonical_lib_hash(data) != info["canonical_sha256"]:
                raise FreezeViolation(f"freeze source content hash mismatch: {info['path']}")
        libs[tier] = StrategyLibrary(tier, data, rng)
    return libs


def _write_json_atomic(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    replace_with_retry(tmp, path)


def build_frozen_manifest(source_info: dict, libs: dict) -> dict:
    tiers = {}
    for tier in TIERS:
        info = source_info["tiers"][tier]
        data = libs[tier].data
        content_hash = canonical_lib_hash(data)
        if content_hash != info["canonical_sha256"] or len(data) != info["count"]:
            raise FreezeViolation(f"initialized library does not match freeze source: {tier}")
        tiers[tier] = dict(info)
    return {"freeze_library": True,
            "empty_library": bool(source_info["empty_library"]),
            "expected_dim": source_info["expected_dim"],
            "init_dir": source_info.get("init_dir"),
            "tiers": tiers}


def manifest_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "freeze_manifest.json"


def write_freeze_manifest(run_dir: str | Path, manifest: dict) -> None:
    _write_json_atomic(manifest_path(run_dir), manifest)


def read_freeze_manifest(run_dir: str | Path) -> dict | None:
    path = manifest_path(run_dir)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest_source(manifest: dict) -> dict:
    raw = {}
    if manifest.get("empty_library"):
        return raw
    init_dir = manifest.get("init_dir")
    if not init_dir:
        raise FreezeViolation("freeze manifest is missing source dir")
    for tier in TIERS:
        info = manifest["tiers"][tier]
        path = Path(info.get("path") or (Path(init_dir) / TIER_FILENAME[tier]))
        if not path.is_file():
            raise FreezeViolation(f"freeze source file missing: {path}")
        actual = raw_file_sha256(path)
        if actual != info["raw_sha256"]:
            raise FreezeViolation(f"freeze source file was modified: {path}")
        raw[tier] = actual
    return raw


def verify_libs_against_manifest(manifest: dict, libs: dict) -> None:
    for tier in TIERS:
        data = libs[tier].data
        expected = manifest["tiers"][tier]["canonical_sha256"]
        if canonical_lib_hash(data) != expected or len(data) != manifest["tiers"][tier]["count"]:
            raise FreezeViolation(f"strategy library content does not match freeze manifest: {tier}")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class FreezeGuard:

    def __init__(self, run_dir: str | Path, libs: dict, manifest: dict | None = None):
        self.run_dir = Path(run_dir)
        self.manifest = manifest if manifest is not None else read_freeze_manifest(self.run_dir)
        if self.manifest is None:
            tiers = {tier: {"path": None, "raw_sha256": None,
                            "count": len(libs[tier]),
                            "canonical_sha256": canonical_lib_hash(libs[tier].data)}
                     for tier in TIERS}
            self.manifest = {"freeze_library": True, "empty_library": False,
                             "expected_dim": None, "init_dir": None, "tiers": tiers}
            write_freeze_manifest(self.run_dir, self.manifest)
        self.initial_hashes = {tier: self.manifest["tiers"][tier]["canonical_sha256"]
                               for tier in TIERS}
        self.initial_counts = {tier: self.manifest["tiers"][tier]["count"]
                               for tier in TIERS}
        self.empty_library = bool(self.manifest.get("empty_library"))
        self.expected_dim = self.manifest.get("expected_dim")
        self.extract_calls = 0
        self.strategy_writes = 0
        self.checks_path = self.run_dir / "freeze_checks.jsonl"
        self.audit_path = self.run_dir / "freeze_audit.json"
        self.latest_entry: dict | None = None
        self.check_count = 0
        if self.has_prior_checks():
            prior = [json.loads(ln) for ln in
                     self.checks_path.read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
            if prior:
                self.check_count = len(prior)
                self.latest_entry = prior[-1]
        verify_libs_against_manifest(self.manifest, libs)

    def has_prior_checks(self) -> bool:
        return self.checks_path.exists() and self.checks_path.stat().st_size > 0

    def assert_libs_unchanged(self, libs: dict) -> None:
        for tier in TIERS:
            if canonical_lib_hash(libs[tier].data) != self.initial_hashes[tier]:
                raise FreezeViolation(f"write to strategy library in freeze mode: {tier}")

    def assert_source_unchanged(self) -> dict:
        return verify_manifest_source(self.manifest)

    def assert_snapshot_matches(self, snapshot_dir: str | Path, label: str) -> dict:
        out = {}
        snap = Path(snapshot_dir)
        for tier in TIERS:
            path = snap / TIER_FILENAME[tier]
            if not path.is_file():
                raise FreezeViolation(f"freeze snapshot is missing file: {path} ({label})")
            data = load_library(path)
            digest = canonical_lib_hash(data)
            if digest != self.initial_hashes[tier]:
                raise FreezeViolation(f"freeze snapshot content does not match initial library: {path} ({label})")
            out[tier] = digest
        return out

    def record(self, stage: str, libs: dict, extra: dict | None = None) -> dict:
        self.assert_libs_unchanged(libs)
        source_raw = self.assert_source_unchanged()
        if self.extract_calls != 0 or self.strategy_writes != 0:
            raise FreezeViolation(
                f"extract or write occurred in freeze mode: extract_calls={self.extract_calls} "
                f"strategy_writes={self.strategy_writes}")
        entry = {
            "ts": _now(),
            "stage": stage,
            "ok": True,
            "tiers": {
                tier: {"count": len(libs[tier]),
                       "canonical_sha256": canonical_lib_hash(libs[tier].data)}
                for tier in TIERS
            },
            "source_raw_sha256": source_raw,
            "extract_calls": self.extract_calls,
            "strategy_writes": self.strategy_writes,
        }
        if extra:
            entry.update(extra)
        with open(self.checks_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.latest_entry = entry
        self.check_count += 1
        if stage == "final":
            audit = {
                "ok": True,
                "manifest": self.manifest,
                "checks": self.check_count,
                "last_check": entry,
                "extract_calls": self.extract_calls,
                "strategy_writes": self.strategy_writes,
            }
            _write_json_atomic(self.audit_path, audit)
        return entry
