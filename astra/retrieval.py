from __future__ import annotations

import copy

import numpy as np


class NumpyRetriever:
    def __init__(self, per_library: int = 3):
        self.per_library = per_library

    def search(self, query_vec: list[float], library: dict,
               k: int | None = None) -> list[tuple[dict, float]]:
        k = k if k is not None else self.per_library
        if not library:
            return []
        names: list[str] = []
        rows: list[list[float]] = []
        for name, item in library.items():
            for emb in item.get("Embedding", []):
                rows.append(emb)
                names.append(name)
        if not rows:
            return []
        matrix = np.asarray(rows, dtype=np.float64)
        query = np.asarray(query_vec, dtype=np.float64)
        matrix = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
        query = query / (np.linalg.norm(query) + 1e-12)
        sims = matrix @ query
        order = np.argsort(-sims)
        seen: set[str] = set()
        out: list[tuple[dict, float]] = []
        for idx in order:
            sim = float(sims[int(idx)])
            name = names[int(idx)]
            if name in seen:
                continue
            seen.add(name)
            item = copy.deepcopy(library[name])
            item.pop("Embedding", None)
            out.append((item, sim))
            if len(out) >= k:
                break
        return out