from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from .utils import replace_with_retry

ATTEMPT_EVENTS_FILE = "attempt_events.jsonl"
ATTEMPT_PENDING_FILE = "attempt_pending.json"


def attempt_key(qid: int, epoch: int) -> str:
    return f"{qid}:{int(epoch)}"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class AttemptJournal:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.events_path = self.run_dir / ATTEMPT_EVENTS_FILE
        self.pending_path = self.run_dir / ATTEMPT_PENDING_FILE
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def append(self, event: str, **fields) -> dict:
        entry = {"ts": _now(), "event": event, **fields}
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return entry

    def read(self) -> list[dict]:
        if not self.events_path.exists():
            return []
        out = []
        with open(self.events_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def events_of(self, event: str) -> list[dict]:
        return [e for e in self.read() if e.get("event") == event]

    def event_keys(self, event: str) -> set[str]:
        return {str(e.get("attempt_key")) for e in self.events_of(event)
                if e.get("attempt_key")}

    def has_event(self, event: str, key: str) -> bool:
        return key in self.event_keys(event)

    def read_pending(self) -> dict | None:
        if not self.pending_path.exists() or self.pending_path.stat().st_size == 0:
            return None
        try:
            return json.loads(self.pending_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def write_pending(self, payload: dict) -> None:
        payload = {**payload, "ts": _now()}
        tmp = self.pending_path.with_name(self.pending_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        replace_with_retry(tmp, self.pending_path)

    def clear_pending(self) -> None:
        self.pending_path.unlink(missing_ok=True)
