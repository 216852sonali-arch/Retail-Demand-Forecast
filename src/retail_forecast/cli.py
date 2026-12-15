"""Command line interface: ``retail-forecast <command>`` (also ``python -m retail_forecast``).

Every pipeline step is a CLI command, so Airflow, CI and humans run exactly the same code.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
import urllib.error
import urllib.request

from retail_forecast.config import load_config
from retail_forecast.logging_utils import get_logger, setup_logging

log = get_logger("retail_forecast.cli")


@contextlib.contextmanager
def pipeline_lock(cfg, timeout_s: int = 3600):
    """Serialise writers (etl / train / export) so overlapping DAG runs cannot corrupt shared files."""
    path = cfg.path("paths.processed_dir") / ".pipeline.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use the native advisory-lock implementation on each platform. Never silently
    # run unlocked: overlapping ETL/train/export jobs can corrupt shared artefacts.
    try:
        import fcntl
        lock_file = open(path, "a+b")
        def lock():
            return fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        def unlock():
            return fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except ImportError:  # Windows
        import msvcrt
        lock_file = open(path, "a+b")
        lock_file.seek(0)
        if lock_file.read(1) == b"":
            lock_file.seek(0)
            lock_file.write(b"0")
            lock_file.flush()
        def lock():
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        def unlock():
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
    try:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                lock()
                break
            except (BlockingIOError, OSError):
                if time.monotonic() > deadline:
                    raise TimeoutError("another pipeline run holds the lock") from None
                time.sleep(1)
        try:
            yield
        finally:
            unlock()
    finally:
        lock_file.close()


def _cmd_etl(cfg, args) -> int:
    from retail_forecast.pipelines.etl import run_etl

    with pipeline_lock(cfg):
        m = run_etl(cfg)
    print(json.dumps({k: m[k] for k in ("rows", "date_min", "date_max", "closure_days", "sha256")}, indent=2))
    return 0


def _cmd_validate(cfg, args) -> int:
    from retail_forecast.pipelines.etl import validate_only

    rep = validate_only(cfg)
    print(json.dumps(rep.to_dict(), indent=2))
    return 0 if rep.ok else 2


def _cmd_eda(cfg, args) -> int:
    from retail_forecast.eda import run_eda

    print(json.dumps(run_eda(cfg), indent=2))
    return 0


def _cmd_train(cfg, args) -> int:
    from retail_forecast.pipelines.train import run_training

    with pipeline_lock(cfg):
        r = run_training(cfg, promote=not args.no_promote)
    print(json.dumps({k: r[k] for k in ("run_id", "promoted", "reason", "serving_model")}, indent=2))
    return 3 if (args.fail_on_reject and not r["promoted"] and not args.no_promote) else 0


def _cmd_export_bi(cfg, args) -> int:
    from retail_forecast.pipelines.bi_export import export_marts

    with pipeline_lock(cfg):
        manifest = export_marts(cfg)
    print(json.dumps(manifest, indent=2))
    return 0


def _cmd_run_all(cfg, args) -> int:
    for fn in (_cmd_etl, _cmd_eda, _cmd_train, _cmd_export_bi):
        rc = fn(cfg, args)
        if rc:
            return rc
    return 0


def _cmd_reload_api(cfg, args) -> int:
    import os

    url = args.url.rstrip("/") + "/admin/reload"
    req = urllib.request.Request(url, method="POST", headers={"X-API-Key": os.environ.get("RF_API_KEY", "")})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - operator-supplied URL
            print(resp.read().decode())
        return 0
    except (urllib.error.URLError, TimeoutError) as exc:
        log.warning("api reload failed (service will pick up the model on restart)", extra={"error": str(exc)})
        return 0 if args.soft else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="retail-forecast", description=__doc__)
    p.add_argument("--config", help="path to config.yaml (default: configs/config.yaml)")
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--text-logs", action="store_true", help="human readable logs instead of JSON")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("etl", help="extract, validate, transform, load").set_defaults(fn=_cmd_etl)
    sub.add_parser("validate", help="run data-quality checks on processed data").set_defaults(fn=_cmd_validate)
    sub.add_parser("eda", help="write exploratory figures").set_defaults(fn=_cmd_eda)
    t = sub.add_parser("train", help="train XGBoost + LSTM, evaluate, register, promote if gate passes")
    t.add_argument("--no-promote", action="store_true")
    t.add_argument("--fail-on-reject", action="store_true", help="exit 3 if the promotion gate rejects")
    t.set_defaults(fn=_cmd_train)
    sub.add_parser("export-bi", help="write Power BI star-schema CSVs").set_defaults(fn=_cmd_export_bi)
    r = sub.add_parser("run-all", help="etl -> eda -> train -> export-bi")
    r.add_argument("--no-promote", action="store_true")
    r.add_argument("--fail-on-reject", action="store_true")
    r.set_defaults(fn=_cmd_run_all)
    rl = sub.add_parser("reload-api", help="ask a running API to hot-reload the production model")
    rl.add_argument("--url", default="http://localhost:8000")
    rl.add_argument("--soft", action="store_true", help="exit 0 even if the API is unreachable")
    rl.set_defaults(fn=_cmd_reload_api)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, json_logs=not args.text_logs)
    cfg = load_config(args.config)
    try:
        return args.fn(cfg, args)
    except Exception:  # noqa: BLE001 - top-level boundary: log once, non-zero exit for schedulers
        log.exception("command failed", extra={"command": args.command})
        return 1


if __name__ == "__main__":
    sys.exit(main())
