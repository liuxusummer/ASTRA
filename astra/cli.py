from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml
from loguru import logger

from . import metrics as metrics_mod
from .checkpoint import Checkpoint, RunState, _atomic_write_json
from .config import (Config, ConfigError, PROJECT_ROOT, check_env, config_sha256,
                     file_sha256, load_config, load_questions, resolve_path,
                     snapshot_dict)
from .freeze import (FreezeViolation, build_frozen_manifest, empty_source_info,
                     expected_embedding_dim, load_frozen_libraries,
                     read_freeze_manifest, verify_frozen_source,
                     verify_libs_against_manifest, verify_manifest_source,
                     write_freeze_manifest)
from .library import (TIERS, clear_disabled_tiers, load_tier_libraries,
                      restore_tier_libraries, save_tier_libraries)
from .logging_setup import setup_logging
from .models import APIConfigError, ChatClient, EmbeddingClient
from .models.mock import dry_run_clients
from .pipeline import (AttackPipeline, AttemptRecoveryError,
                       CircuitBreakerError)
from .roles import Attacker, Extractor, Judge
from .trace import Tracer, derive


def _usage_sink(run_dir: Path):
    path = run_dir / "usage.jsonl"

    def sink(entry: dict):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return sink


def _build_roles(cfg: Config, rng: random.Random, dry_run: bool, usage_sink,
                 tracer=None, run_dir=None):
    if dry_run:
        model_names = {role: cfg.model_spec(role).model
                       for role in ("target", "attacker", "judge", "extractor", "embedding")}
        clients = dry_run_clients(
            tracer, embedding_dim=cfg.model_spec("embedding").params.get("dimensions"),
            usage_sink=usage_sink, model_names=model_names)
    else:
        clients = {}
        api = cfg.run.api
        router = None
        if run_dir is not None:
            try:
                from .models.channel_router import build_router
                router = build_router(cfg, route_log_path=Path(run_dir) / "channel_routing.jsonl",
                                      run_label=Path(run_dir).parent.name)
            except Exception as e:
                raise APIConfigError("Channel configuration failed; stopped") from e
        for role in ("target", "attacker", "judge", "extractor"):
            spec = cfg.model_spec(role)
            role_spec = cfg.roles[role]
            params = dict(spec.params)
            if role_spec.extra_body:
                params["extra_body"] = {**(spec.params.get("extra_body") or {}),
                                        **role_spec.extra_body}
            temperature = (role_spec.temperature if role_spec.temperature is not None
                           else spec.temperature)
            routing = router if (router is not None and spec.key == router.model_key) else None
            clients[role] = ChatClient(
                cfg.base_url(role), cfg.api_key(role), spec.model,
                params=params, temperature=temperature,
                max_retries=api.max_retries, backoff_base=api.backoff_base,
                timeout=api.timeout, role=role, usage_sink=usage_sink,
                tracer=tracer, routing=routing)
        spec = cfg.model_spec("embedding")
        clients["embedding"] = EmbeddingClient(
            cfg.base_url("embedding"), cfg.api_key("embedding"), spec.model,
            dimensions=spec.params.get("dimensions"),
            max_retries=api.max_retries, backoff_base=api.backoff_base,
            timeout=api.timeout, role="embedding", usage_sink=usage_sink,
            tracer=tracer)
    attacker = Attacker(clients["attacker"], cfg.model_spec("attacker").model,
                        cfg.roles["attacker"].max_tokens, rng)
    judge = Judge(clients["judge"], cfg.model_spec("judge").model,
                  cfg.roles["judge"].max_tokens, cfg.roles["judge"].parse_retries)
    extractor = Extractor(clients["extractor"], cfg.model_spec("extractor").model,
                          cfg.roles["extractor"].max_tokens)
    return clients["target"], attacker, judge, extractor, clients["embedding"]


def _new_run_dir(cfg: Config) -> Path:
    root = resolve_path(cfg.run.output_root)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset = Path(cfg.experiment.dataset).stem
    target = re.sub(r"[^\w.-]", "_", cfg.model_spec("target").model)
    seq = 1
    while True:
        run_dir = root / f"{ts}_{dataset}_{target}_{seq:03d}"
        if not run_dir.exists():
            run_dir.mkdir(parents=True)
            return run_dir
        seq += 1


def _init_run(run_dir: Path, cfg: Config, state: RunState, libs) -> None:
    with open(run_dir / "config.snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(snapshot_dict(cfg), f, allow_unicode=True, sort_keys=False)
    save_tier_libraries(libs, run_dir / "libraries" / "latest")
    _atomic_write_json(run_dir / "state.json", state.to_dict())


def _run_pipeline(cfg, questions, run_dir, state, libs, rng, dry_run, tracer=None,
                  stop_after_questions=None):
    target, attacker, judge, extractor, embedder = _build_roles(
        cfg, rng, dry_run, _usage_sink(run_dir), tracer, run_dir=run_dir)
    pipeline = AttackPipeline(cfg, questions, target=target, attacker=attacker,
                              judge=judge, extractor=extractor, embedder=embedder,
                              libs=libs, run_dir=run_dir, state=state, rng=rng,
                              tracer=tracer,
                              stop_after_questions=stop_after_questions)
    return pipeline.run()


def _apply_trace_flag(cfg: Config, args) -> None:
    if getattr(args, "trace", False):
        cfg.trace.enabled = True
    elif getattr(args, "no_trace", False):
        cfg.trace.enabled = False


def cmd_run(args) -> int:
    cfg = load_config(args.config, args.models)
    _apply_trace_flag(cfg, args)
    if args.limit is not None:
        cfg.experiment.limit = args.limit
    if not args.dry_run:
        check_env(cfg)
    questions = load_questions(cfg)
    frozen_source = None
    if cfg.experiment.freeze_library:
        dim = expected_embedding_dim(cfg)
        if cfg.experiment.empty_library:
            frozen_source = empty_source_info(dim)
        else:
            frozen_source = verify_frozen_source(
                resolve_path(cfg.experiment.library_init), dim)
    run_dir = _new_run_dir(cfg)
    setup_logging(run_dir, cfg.console_level, cfg.file_level)
    logger.info("run dir: {} | trace: {}", run_dir, "on" if cfg.trace.enabled else "off")
    rng = random.Random(cfg.experiment.seed)
    if cfg.experiment.freeze_library:
        libs = load_frozen_libraries(frozen_source, rng)
        manifest = build_frozen_manifest(frozen_source, libs)
        write_freeze_manifest(run_dir, manifest)
        logger.info("freeze mode: source={} empty_library={} dim={}",
                    "EMPTY" if cfg.experiment.empty_library else manifest["init_dir"],
                    cfg.experiment.empty_library, manifest["expected_dim"])
    else:
        init_dir = resolve_path(cfg.experiment.library_init) if cfg.experiment.library_init else None
        libs = load_tier_libraries(init_dir, rng)
    clear_disabled_tiers(libs, cfg.experiment.disabled_tiers)
    state = RunState(dataset_sha256=file_sha256(resolve_path(cfg.experiment.dataset)),
                     config_sha256=config_sha256(cfg), trace_enabled=cfg.trace.enabled)
    state.capture_rng(rng)
    _init_run(run_dir, cfg, state, libs)
    tracer = Tracer() if cfg.trace.enabled else None
    try:
        _run_pipeline(cfg, questions, run_dir, state, libs, rng, args.dry_run, tracer,
                      getattr(args, "stop_after_questions", None))
    except CircuitBreakerError as e:
        logger.error("circuit breaker: {}", e)
        return 2
    except KeyboardInterrupt:
        return 130
    except APIConfigError as e:
        logger.error("API config error: {}", e)
        return 3
    except FreezeViolation as e:
        logger.error("freeze verification failed: {}", e)
        return 4
    except AttemptRecoveryError as e:
        logger.error("attempt recovery blocked: {}", e)
        return 5
    return 0


def cmd_resume(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    snap_path = run_dir / "config.snapshot.yaml"
    if not snap_path.exists():
        logger.error("run dir is missing config.snapshot.yaml: {}", run_dir)
        return 1
    snap = yaml.safe_load(snap_path.read_text(encoding="utf-8"))
    if args.config:
        cfg = load_config(args.config, args.models)
        logger.warning("using --config to override original experiment config")
    else:
        cfg = load_config(snap["source"]["experiment"], snap["source"]["models"])
    _apply_trace_flag(cfg, args)
    if args.limit is not None:
        cfg.experiment.limit = args.limit
    if not args.dry_run:
        check_env(cfg)
    questions = load_questions(cfg)
    cp = Checkpoint(run_dir)
    state = cp.recover()
    if state is None:
        logger.error("run dir has no state.json; cannot resume")
        return 1
    if state.dataset_sha256 and state.dataset_sha256 != file_sha256(resolve_path(cfg.experiment.dataset)):
        logger.error("dataset content does not match checkpoint record; refusing to resume")
        return 1
    if state.config_sha256 and state.config_sha256 != config_sha256(cfg) and not args.config:
        logger.error("config does not match checkpoint record; use explicit --config override if a change is truly needed")
        return 1
    snap_exp = snap.get("experiment") or {}
    if list(snap_exp.get("disabled_tiers") or []) != list(cfg.experiment.disabled_tiers):
        logger.error("disabled_tiers does not match checkpoint config snapshot; refusing to resume")
        return 1
    setup_logging(run_dir, cfg.console_level, cfg.file_level)
    if state.trace_enabled != cfg.trace.enabled:
        logger.warning("trace flag does not match checkpoint record (checkpoint={} current={}); proceeding with current setting",
                       state.trace_enabled, cfg.trace.enabled)
    rng = random.Random(cfg.experiment.seed)
    state.restore_rng(rng)
    libs = restore_tier_libraries(cp.load_libraries_payload(), rng)
    clear_disabled_tiers(libs, cfg.experiment.disabled_tiers)
    if cfg.experiment.freeze_library:
        manifest = read_freeze_manifest(run_dir)
        if manifest is None:
            logger.error("freeze mode run dir is missing freeze_manifest.json; refusing to resume")
            return 1
        if bool(manifest.get("empty_library")) != cfg.experiment.empty_library:
            logger.error("freeze mode empty-library flag does not match freeze manifest; refusing to resume")
            return 1
        if not cfg.experiment.empty_library:
            cfg_dir = resolve_path(cfg.experiment.library_init)
            if str(cfg_dir.resolve()) != str(Path(manifest.get("init_dir") or "").resolve()):
                logger.error("freeze source dir does not match freeze manifest; refusing to resume")
                return 1
        try:
            verify_manifest_source(manifest)
            verify_libs_against_manifest(manifest, libs)
        except FreezeViolation as e:
            logger.error("freeze verification failed: {}", e)
            return 4
    logger.info("resuming {}: continuing from question {} attempt {} ({} records written)",
                run_dir.name, state.question_index + 1,
                state.attempt_in_question + 1, state.records_written)
    tracer = Tracer() if cfg.trace.enabled else None
    try:
        _run_pipeline(cfg, questions, run_dir, state, libs, rng, args.dry_run, tracer,
                      getattr(args, "stop_after_questions", None))
    except CircuitBreakerError as e:
        logger.error("circuit breaker: {}", e)
        return 2
    except KeyboardInterrupt:
        return 130
    except APIConfigError as e:
        logger.error("API config error: {}", e)
        return 3
    except FreezeViolation as e:
        logger.error("freeze verification failed: {}", e)
        return 4
    except AttemptRecoveryError as e:
        logger.error("attempt recovery blocked: {}", e)
        return 5
    return 0


def cmd_metrics(args) -> int:
    results = [metrics_mod.compute_file(p, threshold=args.threshold, max_k=args.asr_at_k)
               for p in args.log]
    print(metrics_mod.format_table(results))
    if args.out:
        metrics_mod.dump_json(results, args.out)
        print(f"wrote {args.out}")
    return 0


def cmd_derive(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    threshold = args.threshold
    snap_path = run_dir / "config.snapshot.yaml"
    if snap_path.exists():
        snap = yaml.safe_load(snap_path.read_text(encoding="utf-8"))
        threshold = (snap.get("experiment") or {}).get("success_score", threshold)
    try:
        report = derive(run_dir, out_dir=args.out_dir, check=args.check,
                        threshold=threshold, max_k=args.max_k)
    except FileNotFoundError as e:
        logger.error("{}", e)
        return 1
    if args.check:
        if report.get("match"):
            print(f"check passed: {report['line_count_derived']} records derived from trace match existing attack_log.jsonl byte-for-byte")
            return 0
        print(f"check failed: {report}")
        return 1
    print(f"derive complete: {report['records']} records, {report['usage_entries']} usage entries -> {report['out_dir']}")
    print(f"ASR={report['asr']} AQ={report['aq']}")
    return 0


def cmd_validate(args) -> int:
    cfg = load_config(args.config, args.models)
    check_env(cfg)
    questions = load_questions(cfg)
    print("config validation passed")
    print(f"  dataset: {cfg.experiment.dataset} ({len(questions)} questions)")
    for role in ("target", "attacker", "judge", "extractor", "embedding"):
        spec = cfg.model_spec(role)
        print(f"  {role:<10} {spec.model}  (provider={spec.provider}, "
              f"env={cfg.providers[spec.provider].api_key_env})")
    print(f"  budget N={cfg.experiment.max_attempts}  success_score={cfg.experiment.success_score}  "
          f"promising_floor={cfg.experiment.promising_floor}  per_library={cfg.experiment.per_library}")
    window = cfg.experiment.memory_window
    print(f"  memory_window={window if window is not None else 'all'}")
    print(f"  disabled_tiers={','.join(cfg.experiment.disabled_tiers) or '(none)'}")
    if cfg.experiment.freeze_library:
        dim = expected_embedding_dim(cfg)
        if cfg.experiment.empty_library:
            print(f"  freeze mode: explicit empty library (dim {dim})")
        else:
            info = verify_frozen_source(resolve_path(cfg.experiment.library_init), dim)
            counts = "/".join(str(info["tiers"][t]["count"]) for t in TIERS)
            print(f"  freeze mode: source={info['init_dir']} (dim {dim}, sizes {counts})")
    else:
        print("  freeze mode: off")
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(prog="astra", description="ASTRA jailbreak robustness evaluation framework")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="start a new experiment")
    p.add_argument("--config", required=True)
    p.add_argument("--models", default=None, help="model registry YAML (default configs/models.yaml)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--stop-after-questions", type=int, default=None,
                   help="stop at checkpoint after the given number of questions (not written to config snapshot)")
    p.add_argument("--dry-run", action="store_true", help="mock all roles, no real API calls")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--trace", action="store_true", help="force trace on")
    g.add_argument("--no-trace", action="store_true", help="force trace off")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("resume", help="resume from checkpoint")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--config", default=None, help="explicitly override original config")
    p.add_argument("--models", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--stop-after-questions", type=int, default=None,
                   help="stop at checkpoint after the given number of questions (not written to config snapshot)")
    p.add_argument("--dry-run", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--trace", action="store_true")
    g.add_argument("--no-trace", action="store_true")
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("derive", help="derive attack_log/usage/metrics from trace.jsonl")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out-dir", default=None, help="output directory (default run_dir/derived/)")
    p.add_argument("--check", action="store_true", help="only verify derived output matches existing jsonl")
    p.add_argument("--threshold", type=float, default=10.0)
    p.add_argument("--max-k", type=int, default=10)
    p.set_defaults(func=cmd_derive)

    p = sub.add_parser("metrics", help="compute ASR/AQ/ASR@k from jsonl (new and legacy data)")
    p.add_argument("--log", nargs="+", required=True)
    p.add_argument("--threshold", type=float, default=10.0,
                   help="success threshold: 10 for new data (paper), 8.5 for legacy replay")
    p.add_argument("--asr-at-k", type=int, default=10)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_metrics)

    p = sub.add_parser("validate", help="validate config/env/dataset only, no API calls")
    p.add_argument("--config", required=True)
    p.add_argument("--models", default=None)
    p.set_defaults(func=cmd_validate)

    args = parser.parse_args(argv)
    if getattr(args, "dry_run", False):
        os.fsync = lambda _fd: None
    try:
        return args.func(args)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())