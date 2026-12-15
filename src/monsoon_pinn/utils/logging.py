"""Structured logging setup for MONSOON-PINN."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    level: int | str = logging.INFO,
    log_file: Optional[str | Path] = None,
    name: str = "monsoon_pinn",
) -> logging.Logger:
    """Configure a structured logger with console and optional file output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not logger.handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "monsoon_pinn") -> logging.Logger:
    """Retrieve an existing logger or initialize a default one."""
    logger = logging.getLogger(name)
    if not logger.handlers and name == "monsoon_pinn":
        return setup_logging(name=name)
    return logger
