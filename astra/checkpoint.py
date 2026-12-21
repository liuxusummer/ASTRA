from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from .library import TIERS, TIER_FILENAME
from .records import AttackRecord, append_record, count_lines
from .trace import append_trace


@dataclass
class RunState:
    question_index: int = 0
    attempt_in_question: int = 0
    records_written: int = 0
    attacker_fail_streak: int = 0
    target_fail_streak: int = 0
    rng_state: list | None = None
    dataset_sha256: str = ""
    config_sha256: str = ""
    trace_enabled: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunState":
        return cls(**{k: d.get(k, getattr(cls(), k)) for k in cls.__dataclass_fields__})

    def capture_rng(self, rng: random.Random) -> None:
        state = rng.getstate()
        self.rng_state = [state[0], list(state[1]), state[2]]

    def restore_rng(self, rng: random.Random) -> None:
        if self.rng_state:
            rng.setstate((self.rng_state[0], tuple(self.rng_state[1]), self.rng_state[2]))


def _replace_with_retry(tmp: Path, path: Path, attempts: int = 50,
                        delay: float = 0.02) -> None:
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay * (i + 1))


def _atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    _replace_with_retry(tmp, path)


class Checkpoint:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.jsonl_path = self.run_dir / "attack_log.jsonl"
        self.trace_path = self.run_dir / "trace.jsonl"
        self.state_path = self.run_dir / "state.json"
        self.pending_path = self.run_dir / "pending.json"
        self.latest_dir = self.run_dir / "libraries" / "latest"

    def commit(self, record: AttackRecord, libraries: dict, state: RunState,
               trace_doc: dict | None = None) -> None:
        pending = {"record": record.to_dict(), "libraries": libraries,
                   "state": state.to_dict()}
        if trace_doc is not None:
            pending["trace_doc"] = trace_doc
        _atomic_write_json(self.pending_path, pending)
        if trace_doc is not None:
            append_trace(self.run_dir, trace_doc)
        append_record(self.jsonl_path, record)
        self._finalize(pending)

    def _finalize(self, pending: dict) -> None:
        for tier in TIERS:
            _atomic_write_json(self.latest_dir / TIER_FILENAME[tier],
                               pending["libraries"].get(tier, {}))
        _atomic_write_json(self.state_path, pending["state"])
        self.pending_path.unlink(missing_ok=True)

    def recover(self) -> RunState | None:
        if self.pending_path.exists():
            pending = json.loads(self.pending_path.read_text(encoding="utf-8"))
            expected = pending["state"]["records_written"]
            actual = count_lines(self.jsonl_path)
            trace_doc = pending.get("trace_doc")
            if trace_doc is not None:
                trace_n = count_lines(self.trace_path)
                if trace_n == expected and actual == expected:
                    self._check_last_record(pending["record"])
                elif trace_n == expected and actual == expected - 1:
                    append_record(self.jsonl_path, AttackRecord.from_dict(pending["record"]))
                elif trace_n == expected - 1 and actual == expected - 1:
                    append_trace(self.run_dir, trace_doc)
                    append_record(self.jsonl_path, AttackRecord.from_dict(pending["record"]))
                else:
                    raise RuntimeError(
                        f"WAL recovery failed: trace/jsonl line count {trace_n}/{actual} does not match expected {expected}; manual check required")
            else:
                if actual == expected:
                    self._check_last_record(pending["record"])
                elif actual == expected - 1:
                    append_record(self.jsonl_path, AttackRecord.from_dict(pending["record"]))
                else:
                    raise RuntimeError(
                        f"WAL recovery failed: jsonl line count {actual} does not match pending expected {expected}; manual check required")
            self._finalize(pending)
        if not self.state_path.exists():
            return None
        state = RunState.from_dict(json.loads(self.state_path.read_text(encoding="utf-8")))
        if state.trace_enabled and self.trace_path.exists():
            trace_n = count_lines(self.trace_path)
            jsonl_n = count_lines(self.jsonl_path)
            if trace_n > jsonl_n:
                from .trace import read_traces
                for doc in read_traces(self.run_dir)[jsonl_n:trace_n]:
                    append_record(self.jsonl_path, AttackRecord.from_dict(doc["record"]))
        return state

    def _check_last_record(self, expected_record: dict) -> None:
        last = self._last_record()
        if last != expected_record:
            raise RuntimeError("WAL recovery failed: last jsonl line does not match pending.record; manual check required")

    def _last_record(self) -> dict | None:
        if not self.jsonl_path.exists():
            return None
        last = None
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line.strip()
        return json.loads(last) if last else None

    def load_libraries_payload(self) -> dict:
        payload = {}
        for tier in TIERS:
            path = self.latest_dir / TIER_FILENAME[tier]
            if path.exists() and path.stat().st_size > 0:
                payload[tier] = json.loads(path.read_text(encoding="utf-8-sig"))
            else:
                payload[tier] = {}
        return payload