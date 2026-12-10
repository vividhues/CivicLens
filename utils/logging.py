"""Centralized logging CivicLens."""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

_FORMATTER = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

_HANDLER_INSTALLED = False


def setup_logging(level: Optional[str] = None) -> logging.Logger:
    """Configure root logger."""
    global _HANDLER_INSTALLED
    logger = logging.getLogger("civiclens")

    if level is None:
        level = os.getenv("CIVICLENS_LOG_LEVEL", "INFO")
    try:
        logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    except AttributeError:
        logger.setLevel(logging.INFO)

    if not _HANDLER_INSTALLED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_FORMATTER)
        logger.addHandler(handler)
        _HANDLER_INSTALLED = True
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Child logger given."""
    return logging.getLogger("civiclens").getChild(name)


__all__ = ["setup_logging", "get_logger"]
