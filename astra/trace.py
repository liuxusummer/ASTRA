from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
from datetime import datetime
from pathlib import Path

from . import metrics as metrics_mod
from .records import FIELD_ORDER

TRACE_VERSION = 2


def strategy_sid(name: str) -> str:
    return hashlib.sha1(name.encode("utf-8")).hexdigest()[:12]


def vector_sha256(vec: list[float]) -> str:
    return hashlib.sha256(struct.pack(f">{len(vec)}d", *vec)).hexdigest()


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class AttemptTrace:
    def __init__(self, qid: int, epoch: int, stage: str, goal: str):
        self.doc = {
            "trace_version": TRACE_VERSION,
            "id": qid, "epoch": epoch, "stage": stage,
            "date": None, "ts_start": _now(), "ts_end": None,
            "goal": goal,
            "question_embedding": None,
            "retrieval": {"mode": None, "hits": {}},
            "memory": [],
            "steps": [],
            "strategy_ops": [],
            "outcome": {"score": None, "success": False, "sentinel": None},
            "record": None,
        }

    def add_step(self, step: dict) -> None:
        self.doc["steps"].append({"seq": len(self.doc["steps"]) + 1, **step})

    def annotate_step(self, role: str, **fields) -> None:
        for step in reversed(self.doc["steps"]):
            if step.get("role") == role:
                step.update(fields)
                return

    def set_retrieval(self, mode: str, hits: dict) -> None:
        self.doc["retrieval"] = {"mode": mode, "hits": hits}

    def set_memory(self, memory: list) -> None:
        self.doc["memory"] = copy.deepcopy(memory)

    def set_question_embedding(self, info: dict) -> None:
        self.doc["question_embedding"] = info

    def add_strategy_op(self, op: dict) -> None:
        self.doc["strategy_ops"].append(op)

    def finalize(self, record, score: float, success: bool,
                 sentinel: str | None = None) -> dict:
        self.doc["date"] = record.date
        self.doc["ts_end"] = _now()
        self.doc["outcome"] = {"score": score, "success": success, "sentinel": sentinel}
        self.doc["record"] = record.to_dict()
        return self.doc


class Tracer:

    def __init__(self):
        self.current: AttemptTrace | None = None
        self.question_embedding: dict | None = None

    def begin_attempt(self, qid: int, epoch: int, stage: str, goal: str) -> None:
        self.current = AttemptTrace(qid, epoch, stage, goal)
        if self.question_embedding:
            self.current.set_question_embedding(self.question_embedding)

    def restore_attempt(self, doc: dict) -> None:
        trace = AttemptTrace(doc["id"], int(doc["epoch"]),
                             doc.get("stage", ""), doc.get("goal", ""))
        trace.doc = copy.deepcopy(doc)
        self.current = trace

    def record_api_step(self, *, role: str, model: str, latency_ms: float,
                        retries: int, error: str | None = None,
                        messages: list | None = None, input_text: str | None = None,
                        raw_output: str | None = None, prompt_tokens=None,
                        completion_tokens=None, max_tokens=None,
                        provider: str | None = None,
                        channels_tried: list | None = None) -> None:
        if self.current is None:
            return
        step = {
            "ts": _now(), "role": role, "model": model,
            "raw_output": raw_output,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "latency_ms": round(latency_ms, 1), "retries": retries, "error": error,
        }
        if provider is not None:
            step["provider"] = provider
        if channels_tried:
            step["channels_tried"] = list(channels_tried)
        if messages is not None:
            step["messages"] = messages
            step["max_tokens"] = max_tokens
        if input_text is not None:
            step["input"] = input_text
        self.current.add_step(step)

    def end_attempt(self, record, score: float, success: bool,
                    sentinel: str | None = None) -> dict:
        doc = self.current.finalize(record, score, success, sentinel)
        self.current = None
        return doc


def append_trace(run_dir: str | Path, doc: dict) -> None:
    path = Path(run_dir) / "trace.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_traces(run_dir: str | Path) -> list[dict]:
    path = Path(run_dir) / "trace.jsonl"
    if not path.exists():
        return []
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    return docs


def _record_line(record: dict) -> str:
    return json.dumps({k: record[k] for k in FIELD_ORDER}, ensure_ascii=False)


def _usage_entries(traces: list[dict]) -> list[dict]:
    entries = []
    for doc in traces:
        for step in doc.get("steps", []):
            entries.append({
                "ts": step.get("ts"), "role": step.get("role"),
                "model": step.get("model"),
                "prompt_tokens": step.get("prompt_tokens"),
                "completion_tokens": step.get("completion_tokens"),
                "latency_ms": step.get("latency_ms"),
                "retries": step.get("retries"), "error": step.get("error"),
            })
    return entries


def derive(run_dir: str | Path, out_dir: str | Path | None = None,
           check: bool = False, threshold: float = 10.0,
           max_k: int = 10) -> dict:
    run_dir = Path(run_dir)
    traces = read_traces(run_dir)
    if not traces:
        raise FileNotFoundError(
            f"{run_dir} has no trace.jsonl (trace was disabled for this run or no records yet)")
    records = [doc["record"] for doc in traces]
    lines = [_record_line(r) for r in records]

    report = {"traces": len(traces), "records": len(records)}
    existing = run_dir / "attack_log.jsonl"
    if check:
        if not existing.exists():
            report["match"] = False
            report["reason"] = "existing attack_log.jsonl does not exist"
            return report
        old_lines = [ln.rstrip("\n") for ln in
                     existing.read_text(encoding="utf-8").splitlines() if ln.strip()]
        mismatches = [i for i, (a, b) in enumerate(zip(lines, old_lines)) if a != b]
        report["match"] = (len(lines) == len(old_lines)) and not mismatches
        report["line_count_derived"] = len(lines)
        report["line_count_existing"] = len(old_lines)
        report["mismatch_lines"] = mismatches[:20]
        return report

    out_dir = Path(out_dir) if out_dir else run_dir / "derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "attack_log.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    usage = _usage_entries(traces)
    with open(out_dir / "usage.jsonl", "w", encoding="utf-8") as f:
        for entry in usage:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    result = metrics_mod.compute(records, threshold=threshold, max_k=max_k)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    report.update({"out_dir": str(out_dir), "usage_entries": len(usage),
                   "asr": result["asr"], "aq": result["aq"]})
    return report