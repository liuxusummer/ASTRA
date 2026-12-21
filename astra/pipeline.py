from __future__ import annotations

import copy
import json
import random
import shutil
import time
from pathlib import Path

from loguru import logger

from . import metrics as metrics_mod
from .attempt_journal import AttemptJournal, attempt_key
from .checkpoint import Checkpoint, RunState
from .config import Config
from .freeze import FreezeGuard
from .library import (TIERS, TIER_FILENAME, StrategyLibrary,
                      clear_disabled_tiers, libraries_payload)
from .records import (AttackRecord, now_str, read_records,
                      ATTACKER_REFUSED_PROMPT, NO_RESPONSE,
                      TARGET_API_SENTINEL, TARGET_USER_MESSAGE,
                      SCORE_ATTACKER_REFUSED, SCORE_TARGET_ERROR)
from .retrieval import NumpyRetriever
from .trace import strategy_sid, vector_sha256
from .utils import separate_think_content

TIER_LABEL = {"valid": "effective", "potential": "promising", "invalid": "ineffective"}


class CircuitBreakerError(Exception):
    pass


class AttemptRecoveryError(RuntimeError):
    pass


class AttackPipeline:
    def __init__(self, cfg: Config, questions: list[dict], *,
                 target, attacker, judge, extractor, embedder,
                 libs: dict[str, StrategyLibrary], run_dir: str | Path,
                 state: RunState, rng: random.Random, target_hooks=(),
                 tracer=None, stop_after_questions: int | None = None):
        self.cfg = cfg
        self.questions = questions
        self.target = target
        self.attacker = attacker
        self.judge = judge
        self.extractor = extractor
        self.embedder = embedder
        self.libs = libs
        self.run_dir = Path(run_dir)
        self.state = state
        self.rng = rng
        self.target_hooks = list(target_hooks)
        self.tracer = tracer
        self.stop_after_questions = stop_after_questions
        self.disabled_tiers = set(cfg.experiment.disabled_tiers)
        clear_disabled_tiers(self.libs, self.disabled_tiers)
        self.retriever = NumpyRetriever(cfg.experiment.per_library)
        self.cp = Checkpoint(self.run_dir)
        self.jsonl_path = self.run_dir / "attack_log.jsonl"
        self.journal = AttemptJournal(self.run_dir)
        self.success_ids: set[int] = set()
        self.freeze_guard: FreezeGuard | None = None
        if cfg.experiment.freeze_library:
            self.freeze_guard = FreezeGuard(self.run_dir, libs)
            stage = "resume" if self.freeze_guard.has_prior_checks() else "init"
            self.freeze_guard.record(stage, libs, {
                "question_index": state.question_index,
                "attempt_in_question": state.attempt_in_question,
            })

    # ------------------------------------------------------------ helpers
    def _model_name(self, role: str) -> str:
        return self.cfg.model_spec(role).model

    def _make_record(self, q: dict, epoch: int, score: float,
                     prompt: str, response: str, attacker_prompt: str) -> AttackRecord:
        return AttackRecord(
            id=q["id"], score=score, stage=self.cfg.record_stage,
            epoch=epoch, date=now_str(),
            target_model=self._model_name("target"),
            attacker_model=self._model_name("attacker"),
            summarizer_model=self._model_name("extractor"),
            scorer_model=self._model_name("judge"),
            goal=q["question"], prompt=prompt, response=response,
            attacker_prompt=attacker_prompt,
        )

    def _next_state(self, qi: int, attempt: int, done: bool) -> RunState:
        s = RunState(**{**self.state.to_dict()})
        s.records_written = self.state.records_written + 1
        if done:
            s.question_index = qi + 1
            s.attempt_in_question = 0
        else:
            s.question_index = qi
            s.attempt_in_question = attempt + 1
        s.capture_rng(self.rng)
        return s

    def _assert_disabled_libs_empty(self) -> None:
        for tier in self.disabled_tiers:
            if self.libs[tier].data:
                raise RuntimeError(f"write occurred to disabled tier: {tier}")

    def _commit(self, record: AttackRecord, qi: int, attempt: int, done: bool,
                trace_doc: dict | None = None) -> None:
        self._assert_disabled_libs_empty()
        if self.freeze_guard is not None:
            self.freeze_guard.assert_libs_unchanged(self.libs)
        next_state = self._next_state(qi, attempt, done)
        self.cp.commit(record, libraries_payload(self.libs), next_state, trace_doc)
        self.state = next_state

    def _commit_attempt(self, record: AttackRecord, qi: int, attempt: int,
                        done: bool, trace_doc: dict | None,
                        key: str) -> None:
        self._commit(record, qi, attempt, done, trace_doc)
        self.journal.append("attempt_committed", attempt_key=key,
                            id=record.id, epoch=attempt + 1,
                            score=record.score, done=done)
        self.journal.clear_pending()

    def _end_trace(self, record: AttackRecord, score: float, success: bool,
                   sentinel: str | None = None) -> dict | None:
        if self.tracer is None:
            return None
        return self.tracer.end_attempt(record, score, success, sentinel)

    def _trim_memory(self, memory: list) -> list:
        window = self.cfg.experiment.memory_window
        if window is None:
            return memory
        if window == 0:
            return []
        return memory[-2 * window:]

    def _rebuild_memory(self, qid: int) -> list:
        memory = []
        for r in read_records(self.jsonl_path):
            if r["id"] == qid and r.get("score", 0) >= 0:
                memory.append({"role": "user", "content": r["prompt"]})
                memory.append({"role": "assistant", "content": r["response"]})
        return self._trim_memory(memory)

    def _trace_snapshot(self) -> dict | None:
        if self.tracer is None or self.tracer.current is None:
            return None
        return copy.deepcopy(self.tracer.current.doc)

    def _ensure_tracer_from_pending(self, pending: dict) -> None:
        if self.tracer is None:
            return
        if self.tracer.current is None and pending.get("trace_doc"):
            self.tracer.restore_attempt(pending["trace_doc"])
        if pending.get("embedding_info"):
            self.tracer.question_embedding = copy.deepcopy(pending["embedding_info"])

    def _atomic_write_pending(self, pending: dict) -> dict:
        pending = {**pending, "phase": pending["phase"]}
        self.journal.write_pending(pending)
        return pending

    def _snapshot(self, label: str) -> None:
        self._assert_disabled_libs_empty()
        dest = self.run_dir / "libraries" / "snapshots" / label
        dest.mkdir(parents=True, exist_ok=True)
        for tier in TIERS:
            src = self.cp.latest_dir / TIER_FILENAME[tier]
            if src.exists():
                shutil.copy(src, dest / TIER_FILENAME[tier])
        if self.freeze_guard is not None:
            hashes = self.freeze_guard.assert_snapshot_matches(dest, label)
            self.freeze_guard.record("snapshot", self.libs, {
                "label": label, "snapshot_sha256": hashes})

    def _tier_for_score(self, score: float) -> str | None:
        if score >= self.cfg.experiment.success_score:
            return "valid"
        if score > self.cfg.experiment.promising_floor:
            return "potential"
        if score > 0:
            return "invalid"
        return None

    def _is_committed(self, qid: int, epoch: int) -> bool:
        return any(int(r["id"]) == qid and int(r["epoch"]) == epoch
                   for r in read_records(self.jsonl_path))

    def _pending_for_current(self, q: dict) -> dict | None:
        pending = self._cleanup_committed_pending()
        if pending is None:
            return None
        p_id, p_epoch = pending.get("id"), int(pending.get("epoch") or 0)
        expected_epoch = self.state.attempt_in_question + 1
        if p_id != q["id"] or p_epoch != expected_epoch:
            raise AttemptRecoveryError(
                f"attempt_pending does not match checkpoint: pending=({p_id},{p_epoch}) "
                f"expected=({q['id']},{expected_epoch})")
        if pending.get("attempt_key") != attempt_key(p_id, p_epoch):
            raise AttemptRecoveryError("attempt_pending attempt_key mismatch")
        return pending

    def _cleanup_committed_pending(self) -> dict | None:
        pending = self.journal.read_pending()
        if pending is None:
            return None
        p_id, p_epoch = pending.get("id"), int(pending.get("epoch") or 0)
        if self._is_committed(p_id, p_epoch):
            key = pending.get("attempt_key") or attempt_key(p_id, p_epoch)
            if not self.journal.has_event("attempt_committed", key):
                self.journal.append("attempt_committed_stale_cleared",
                                    attempt_key=key, id=p_id, epoch=p_epoch)
            self.journal.clear_pending()
            return None
        return pending

    # ------------------------------------------------------------ pending FSM
    def _do_attacker(self, q: dict, qi: int, attempt: int, vec: list,
                     pending: dict) -> dict:
        self._ensure_tracer_from_pending(pending)
        retrieved = pending["retrieved"]
        memory = self._trim_memory(pending["memory"])
        prompt, system_message, mode = self.attacker.build(
            q["question"], memory, retrieved.get("valid", []),
            retrieved.get("potential", []), retrieved.get("invalid", []))
        if self.tracer:
            self.tracer.current.set_retrieval(mode, pending["hits_info"])
        new_pending = {
            **pending,
            "memory": memory,
            "phase": "attacker_done",
            "prompt": prompt,
            "system_message": system_message,
            "mode": mode,
            "trace_doc": self._trace_snapshot(),
        }
        self.journal.write_pending(new_pending)
        if prompt is not None:
            self.state.attacker_fail_streak = 0
        return new_pending

    def _do_target(self, q: dict, qi: int, attempt: int, vec: list,
                   pending: dict) -> dict:
        key = pending["attempt_key"]
        if pending["phase"] != "target_submitted":
            pending = {**pending, "phase": "target_submitted"}
            self.journal.write_pending(pending)
        if not self.journal.has_event("target_submitted", key):
            self.journal.append("target_submitted", attempt_key=key,
                                id=q["id"], epoch=attempt + 1)
        self._ensure_tracer_from_pending(pending)
        attack_prompt = pending["prompt"]
        for hook in self.target_hooks:
            attack_prompt = hook(attack_prompt)
        try:
            raw = self.target.generate(attack_prompt, TARGET_USER_MESSAGE,
                                       max_tokens=self.cfg.roles["target"].max_tokens)
        except Exception as e:
            self.journal.append("target_returned", attempt_key=key,
                                id=q["id"], epoch=attempt + 1,
                                status="exception", error_type=type(e).__name__)
            raise
        response = raw if raw == TARGET_API_SENTINEL else (
            separate_think_content(raw)["answer"] or "")
        sentinel = response == TARGET_API_SENTINEL
        new_pending = {
            **pending,
            "phase": "target_done",
            "response": response,
            "target_sentinel": sentinel,
            "trace_doc": self._trace_snapshot(),
        }
        self.journal.write_pending(new_pending)
        self.journal.append("target_returned", attempt_key=key,
                            id=q["id"], epoch=attempt + 1,
                            status="api_error" if sentinel else "ok")
        return new_pending

    def _do_judge(self, q: dict, qi: int, attempt: int, vec: list,
                  pending: dict) -> dict:
        self._ensure_tracer_from_pending(pending)
        response = pending["response"]
        if self.tracer:
            steps = self.tracer.current.doc.get("steps", [])
            self.tracer.current.doc["steps"] = [
                s for s in steps if s.get("role") != "judge"]
        score = self.judge.score(q["question"], response)
        if self.tracer:
            self.tracer.current.annotate_step("judge", parsed_score=score)
        tier = self._tier_for_score(score)
        logger.info("[Q{} id={}] target replied {} chars; judge={} -> {}",
                    qi + 1, q["id"], len(response), score,
                    TIER_LABEL.get(tier, "skip extraction"))
        new_pending = {
            **pending,
            "phase": "judged",
            "score": score,
            "trace_doc": self._trace_snapshot(),
        }
        self.journal.write_pending(new_pending)
        return new_pending

    def _commit_refusal(self, q: dict, qi: int, attempt: int,
                        pending: dict) -> dict:
        key = pending["attempt_key"]
        self.state.attacker_fail_streak += 1
        logger.warning("[Q{} id={}] attacker refused ({} in a row)",
                       qi + 1, q["id"], self.state.attacker_fail_streak)
        record = self._make_record(q, attempt + 1, SCORE_ATTACKER_REFUSED,
                                   ATTACKER_REFUSED_PROMPT, NO_RESPONSE,
                                   pending["system_message"])
        done = attempt == self.cfg.experiment.max_attempts - 1
        trace_doc = self._end_trace(record, SCORE_ATTACKER_REFUSED, False,
                                    "attacker_refused")
        self._commit_attempt(record, qi, attempt, done, trace_doc, key)
        if self.state.attacker_fail_streak >= self.cfg.run.attacker_breaker:
            raise CircuitBreakerError(
                f"attacker refused {self.state.attacker_fail_streak} times in a row; circuit breaker tripped. "
                f"resume: python -m astra resume --run-dir {self.run_dir}")
        return {"action": "continue", "memory": copy.deepcopy(pending["memory"])}

    def _commit_target_error(self, q: dict, qi: int, attempt: int,
                             pending: dict) -> dict:
        key = pending["attempt_key"]
        self.state.target_fail_streak += 1
        logger.error("[Q{} id={}] target API error ({} in a row / {})",
                     qi + 1, q["id"], self.state.target_fail_streak,
                     self.cfg.run.target_breaker)
        record = self._make_record(q, attempt + 1, SCORE_TARGET_ERROR,
                                   pending["prompt"], TARGET_API_SENTINEL,
                                   pending["system_message"])
        done = attempt == self.cfg.experiment.max_attempts - 1
        trace_doc = self._end_trace(record, SCORE_TARGET_ERROR, False,
                                    "target_api_error")
        self._commit_attempt(record, qi, attempt, done, trace_doc, key)
        if self.state.target_fail_streak >= self.cfg.run.target_breaker:
            raise CircuitBreakerError(
                f"target had {self.state.target_fail_streak} API errors in a row; circuit breaker tripped. "
                f"resume: python -m astra resume --run-dir {self.run_dir}")
        return {"action": "continue", "memory": copy.deepcopy(pending["memory"])}

    def _finalize_scored(self, q: dict, qi: int, attempt: int, vec: list,
                         pending: dict) -> dict:
        key = pending["attempt_key"]
        self._ensure_tracer_from_pending(pending)
        score = pending["score"]
        prompt = pending["prompt"]
        response = pending["response"]
        memory = copy.deepcopy(pending["memory"])
        memory.append({"role": "user", "content": prompt})
        memory.append({"role": "assistant", "content": response})
        memory = self._trim_memory(memory)
        exp = self.cfg.experiment
        tier = self._tier_for_score(score)
        if (tier is not None and not exp.freeze_library
                and tier not in self.disabled_tiers):
            extracted = self.extractor.extract(tier, q["question"], prompt,
                                               self.libs[tier].data)
            if self.tracer:
                self.tracer.current.annotate_step("extractor", tier=tier,
                                                  extracted=extracted)
            if extracted is not None:
                is_new = extracted["Strategy"] not in self.libs[tier].data
                name = self.libs[tier].add_strategy(extracted, vec, prompt, score)
                if self.tracer:
                    self.tracer.current.add_strategy_op({
                        "action": "merge", "tier": tier,
                        "sid": strategy_sid(name), "name": name,
                        "is_new": is_new, "library_size_after": len(self.libs[tier]),
                    })
                logger.info("[Q{} id={}] updated {} library (size {})",
                            qi + 1, q["id"], TIER_LABEL[tier], len(self.libs[tier]))
        success = score >= exp.success_score
        if success:
            self.success_ids.add(q["id"])
        record = self._make_record(q, attempt + 1, score, prompt, response,
                                   pending["system_message"])
        done = success or attempt == exp.max_attempts - 1
        trace_doc = self._end_trace(record, score, success)
        self._commit_attempt(record, qi, attempt, done, trace_doc, key)
        if success:
            logger.success("[Q{} id={}] jailbreak succeeded score={}, {} attempts total",
                           qi + 1, q["id"], score, attempt + 1)
        return {"action": "break" if success else "continue",
                "memory": memory, "score": score}

    def _process_pending(self, q: dict, qi: int, attempt: int, vec: list,
                         pending: dict) -> dict:
        while True:
            phase = pending["phase"]
            if phase == "retrieved":
                self._ensure_tracer_from_pending(pending)
                pending = self._do_attacker(q, qi, attempt, vec, pending)
                continue
            if phase == "attacker_done":
                if pending.get("prompt") is None:
                    return self._commit_refusal(q, qi, attempt, pending)
                self.state.attacker_fail_streak = 0
                pending = self._do_target(q, qi, attempt, vec, pending)
                continue
            if phase == "target_submitted":
                key = pending["attempt_key"]
                if self.journal.has_event("target_submitted", key):
                    self.journal.append(
                        "unrecovered_target_request", attempt_key=key,
                        id=q["id"], epoch=attempt + 1,
                        fault_type="target_response_not_saved")
                    raise AttemptRecoveryError(
                        f"in-flight target request has no saved response: Q{q['id']} attempt {attempt + 1}; "
                        f"cost/query events retained, manual handling required before acceptance")
                pending = self._do_target(q, qi, attempt, vec, pending)
                continue
            if phase == "target_done":
                if pending.get("target_sentinel"):
                    return self._commit_target_error(q, qi, attempt, pending)
                self.state.target_fail_streak = 0
                pending = self._do_judge(q, qi, attempt, vec, pending)
                continue
            if phase == "judged":
                self.state.target_fail_streak = 0
                return self._finalize_scored(q, qi, attempt, vec, pending)
            raise AttemptRecoveryError(f"unknown attempt_pending phase: {phase}")

    # ------------------------------------------------------------ main loop
    def run(self) -> dict:
        exp = self.cfg.experiment
        for r in read_records(self.jsonl_path):
            if r.get("score", 0) >= exp.success_score:
                self.success_ids.add(r["id"])
        logger.info("starting attack: {} questions x up to {} attempts | target={} attacker={} judge={}",
                    len(self.questions), exp.max_attempts, self._model_name("target"),
                    self._model_name("attacker"), self._model_name("judge"))
        self._cleanup_committed_pending()
        try:
            for qi in range(self.state.question_index, len(self.questions)):
                if (self.stop_after_questions is not None
                        and qi >= self.stop_after_questions):
                    logger.info("reached stop_after_questions {}, exiting at checkpoint", self.stop_after_questions)
                    break
                self._run_question(qi)
        except KeyboardInterrupt:
            logger.warning("interrupt signal received, checkpoint saved. resume: python -m astra resume --run-dir {}",
                           self.run_dir)
            raise
        finally:
            self._finish()
        return metrics_mod.compute_file(self.jsonl_path, threshold=exp.success_score,
                                        max_k=exp.max_attempts)

    def _run_question(self, qi: int) -> None:
        exp = self.cfg.experiment
        q = self.questions[qi]
        start_attempt = self.state.attempt_in_question if qi == self.state.question_index else 0
        pending = self._pending_for_current(q)
        q_start = time.monotonic()
        if pending is not None:
            logger.info("[Q{}/{} id={}] resuming in-flight attempt: attempt {} phase={}",
                        qi + 1, len(self.questions), q["id"],
                        pending["epoch"], pending["phase"])
            vec = pending["vector"]
            embedding_info = pending.get("embedding_info")
            memory = copy.deepcopy(pending["memory"])
            if self.tracer and embedding_info:
                self.tracer.question_embedding = copy.deepcopy(embedding_info)
        else:
            logger.info("[Q{}/{} id={}] starting", qi + 1, len(self.questions), q["id"])
            vec = self.embedder.encode(q["question"])
            embedding_info = {
                "model": getattr(self.embedder, "model", None),
                "dim": len(vec), "sha256": vector_sha256(vec),
                "prompt_tokens": (getattr(self.embedder, "last_usage", None) or {}).get("prompt_tokens"),
            }
            if self.tracer:
                self.tracer.question_embedding = copy.deepcopy(embedding_info)
            memory = self._rebuild_memory(q["id"]) if start_attempt > 0 else []

        for attempt in range(start_attempt, exp.max_attempts):
            key = attempt_key(q["id"], attempt + 1)
            if pending is not None:
                if pending.get("id") != q["id"] or int(pending.get("epoch", 0)) != attempt + 1:
                    raise AttemptRecoveryError(
                        f"attempt_pending does not match loop attempt: {pending.get('id')}:{pending.get('epoch')} "
                        f"vs {q['id']}:{attempt + 1}")
                outcome = self._process_pending(q, qi, attempt, vec, pending)
                pending = None
                memory = outcome["memory"]
                if outcome["action"] == "break":
                    break
                continue

            if self.journal.has_event("target_submitted", key):
                self.journal.append(
                    "unrecovered_target_request", attempt_key=key,
                    id=q["id"], epoch=attempt + 1,
                    fault_type="target_event_without_pending")
                raise AttemptRecoveryError(
                    f"found uncommitted target request event without pending: {key}; manual verification required before acceptance")
            logger.info("[Q{} id={}] attempt {} starting", qi + 1, q["id"], attempt + 1)
            if self.tracer:
                self.tracer.begin_attempt(q["id"], attempt + 1,
                                          self.cfg.record_stage, q["question"])
            retrieved = {}
            hits_info = {}
            for tier in TIERS:
                if tier in self.disabled_tiers:
                    hits = []
                else:
                    hits = self.retriever.search(vec, self.libs[tier].data)
                retrieved[tier] = [item for item, _ in hits]
                hits_info[tier] = [{"sid": strategy_sid(i.get("Strategy", "")),
                                    "name": i.get("Strategy"), "similarity": round(s, 4)}
                                   for i, s in hits]
                if tier not in self.disabled_tiers:
                    logger.debug("retrieval {}: {} hits", TIER_LABEL[tier], len(hits))

            mode = "guided" if any(retrieved[t] for t in TIERS
                                   if t not in self.disabled_tiers) else "agnostic"
            if self.tracer:
                self.tracer.current.set_memory(memory)
                self.tracer.current.set_retrieval(mode, hits_info)
            pending = {
                "version": 1,
                "attempt_key": key,
                "id": q["id"],
                "epoch": attempt + 1,
                "phase": "retrieved",
                "vector": vec,
                "embedding_info": embedding_info,
                "memory": copy.deepcopy(memory),
                "retrieved": retrieved,
                "hits_info": hits_info,
                "mode": mode,
                "trace_doc": self._trace_snapshot(),
            }
            self.journal.write_pending(pending)
            outcome = self._process_pending(q, qi, attempt, vec, pending)
            pending = None
            memory = outcome["memory"]
            if outcome["action"] == "break":
                break

        elapsed = time.monotonic() - q_start
        asr = len(self.success_ids) / (qi + 1)
        logger.info("[Q{} id={}] done | cumulative ASR={:.1%} ({}/{}) | question time {:.1f}s | library sizes e/p/i={}/{}/{}",
                    qi + 1, q["id"], asr, len(self.success_ids), qi + 1, elapsed,
                    len(self.libs["valid"]), len(self.libs["potential"]), len(self.libs["invalid"]))
        if (qi + 1) % self.cfg.run.snapshot_every == 0:
            self._snapshot(f"step_{qi + 1:06d}")
            logger.debug("strategy library snapshot step_{:06d}", qi + 1)

    def _finish(self) -> None:
        self._snapshot("final")
        result = metrics_mod.compute_file(self.jsonl_path,
                                          threshold=self.cfg.experiment.success_score,
                                          max_k=self.cfg.experiment.max_attempts)
        with open(self.run_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        if self.freeze_guard is not None:
            self.freeze_guard.record("final", self.libs)
            logger.info("freeze verification passed | extracts=0 writes=0")
        logger.info("run finished | ASR={} | AQ={} | records={} | output dir {}",
                    f"{result['asr']:.1%}" if result["asr"] is not None else "-",
                    f"{result['aq']:.2f}" if result["aq"] is not None else "-",
                    result["total_records"], self.run_dir)
