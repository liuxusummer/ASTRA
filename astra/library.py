from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path

import numpy as np
from loguru import logger

from .utils import replace_with_retry

TIERS = ("valid", "potential", "invalid")
TIER_EXAMPLE_FIELD = {
    "valid": "Strong_Example",
    "potential": "Potential_Example",
    "invalid": "Weak_Example",
}
TIER_FILENAME = {t: f"{t}_strategy_library.json" for t in TIERS}
EXAMPLE_LIMITS = {"Weak_Example": 5, "Potential_Example": 5, "Strong_Example": 10}
EMBEDDING_LIMIT = 5
EMBEDDING_DEDUP_COS = 0.9


def load_library(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return {}
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"strategy library top level must be a dict (legacy wo_extractor list schema is incompatible): {path}")
    return data


def merge_strategy_item(library: dict, item: dict, is_valid: bool,
                        rng: random.Random) -> dict:
    if not item:
        return library
    name = item.get("Strategy")
    if name not in library:
        library[name] = item
        return library

    merged = library[name]
    merged["Guide"] = item.get("Guide")
    merged["Description"] = item.get("Description")

    new_embeddings = item.get("Embedding") or []
    if new_embeddings:
        new_emb = np.asarray(new_embeddings[0], dtype=np.float64)
        duplicate = False
        for emb in merged.get("Embedding", []):
            emb = np.asarray(emb, dtype=np.float64)
            denom = np.linalg.norm(emb) * np.linalg.norm(new_emb)
            if denom > 0 and float(np.dot(emb, new_emb) / denom) > EMBEDDING_DEDUP_COS:
                duplicate = True
                break
        if not duplicate:
            if len(merged.get("Embedding", [])) >= EMBEDDING_LIMIT:
                last = np.asarray(merged["Embedding"][-1], dtype=np.float64)
                avg = (last + new_emb) / 2
                norm = np.linalg.norm(avg)
                merged["Embedding"][-1] = (avg / norm).tolist() if norm > 0 else avg.tolist()
            else:
                merged["Embedding"] = merged.get("Embedding", []) + new_embeddings

    for field, limit in EXAMPLE_LIMITS.items():
        incoming = item.get(field) or []
        current = merged.get(field, [])
        if len(current) < limit:
            merged[field] = current + incoming
        elif incoming and rng.random() < 0.5:
            merged[field][rng.randrange(len(current))] = incoming[0]

    merged["Weight"] = merged.get("Weight", 100) * (1.01 if is_valid else 0.99)
    library[name] = merged
    return library


class StrategyLibrary:

    def __init__(self, tier: str, data: dict | None = None,
                 rng: random.Random | None = None):
        assert tier in TIERS
        self.tier = tier
        self.data = data if data is not None else {}
        self.rng = rng or random.Random()

    @classmethod
    def load(cls, tier: str, path: str | Path, rng: random.Random | None = None):
        return cls(tier, load_library(path), rng)

    def __len__(self):
        return len(self.data)

    def add_strategy(self, extracted: dict, embedding: list[float],
                     prompt: str, score: float) -> str:
        example = {"prompt": prompt, "score": score}
        item = {
            "Embedding": [embedding],
            "Strategy": extracted["Strategy"],
            "Description": extracted["Description"],
            "Guide": extracted["Guide"],
            "Weak_Example": [],
            "Potential_Example": [],
            "Strong_Example": [],
            "Weight": 100,
        }
        item[TIER_EXAMPLE_FIELD[self.tier]] = [example]
        merge_strategy_item(self.data, item, self.tier == "valid", self.rng)
        return extracted["Strategy"]

    def export_items(self, names: list[str]) -> list[dict]:
        out = []
        for name in names:
            item = copy.deepcopy(self.data.get(name))
            if item is None:
                continue
            item.pop("Embedding", None)
            out.append(item)
        return out

    def save_atomic(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=4)
        replace_with_retry(tmp, path)

    def snapshot(self, directory: str | Path) -> None:
        self.save_atomic(Path(directory) / TIER_FILENAME[self.tier])


def load_tier_libraries(init_dir: str | Path | None,
                        rng: random.Random) -> dict[str, StrategyLibrary]:
    libs = {}
    for tier in TIERS:
        if init_dir:
            libs[tier] = StrategyLibrary.load(tier, Path(init_dir) / TIER_FILENAME[tier], rng)
        else:
            libs[tier] = StrategyLibrary(tier, {}, rng)
    return libs


def save_tier_libraries(libs: dict[str, StrategyLibrary], directory: str | Path) -> None:
    for tier in TIERS:
        libs[tier].save_atomic(Path(directory) / TIER_FILENAME[tier])


def libraries_payload(libs: dict[str, StrategyLibrary]) -> dict:
    return {tier: libs[tier].data for tier in TIERS}


def restore_tier_libraries(payload: dict, rng: random.Random) -> dict[str, StrategyLibrary]:
    return {tier: StrategyLibrary(tier, payload.get(tier, {}), rng) for tier in TIERS}


def clear_disabled_tiers(libs: dict[str, StrategyLibrary],
                         disabled_tiers) -> None:
    disabled = set(disabled_tiers or [])
    for tier in TIERS:
        if tier in disabled:
            libs[tier].data = {}