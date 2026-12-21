from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def setup_logging(run_dir: str | Path, console_level: str = "INFO",
                  file_level: str = "DEBUG") -> None:
    for stream in (sys.stderr, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    logger.remove()
    logger.add(
        sys.stderr, level=console_level, colorize=True,
        diagnose=False, backtrace=False,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {message}",
    )
    logger.add(
        Path(run_dir) / "events.log", level=file_level, encoding="utf-8",
        rotation="50 MB", retention=5,
        diagnose=False, backtrace=False,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <7} | {name}:{line} | {message}",
    )