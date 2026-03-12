"""Logging setup for the LLM evaluation framework.

Provides a get_logger() factory that attaches:
  - A colour-coded console handler (stdout)
  - A rotating file handler writing to data/logs/

Log format: YYYY-MM-DD HH:MM:SS | LEVEL    | logger_name | message
"""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LOG_DIR = Path(os.getenv("LOG_DIR", "data/logs"))
_MAX_BYTES = 5 * 1024 * 1024   # 5 MB per log file
_BACKUP_COUNT = 5               # keep up to 5 rotated files
_DATE_FMT = "%Y-%m-%d %H:%M:%S"
_PLAIN_FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


# ---------------------------------------------------------------------------
# Colour support (no third-party deps)
# ---------------------------------------------------------------------------

_ANSI_RESET = "\033[0m"
_LEVEL_COLOURS: dict[int, str] = {
    logging.DEBUG:    "\033[36m",   # cyan
    logging.INFO:     "\033[32m",   # green
    logging.WARNING:  "\033[33m",   # yellow
    logging.ERROR:    "\033[31m",   # red
    logging.CRITICAL: "\033[35m",   # magenta
}


class _ColourFormatter(logging.Formatter):
    """Formatter that prepends an ANSI colour code to the level name."""

    def format(self, record: logging.LogRecord) -> str:
        colour = _LEVEL_COLOURS.get(record.levelno, "")
        record.levelname = f"{colour}{record.levelname:<8}{_ANSI_RESET}"
        return super().format(record)


def _supports_colour(stream: object) -> bool:
    """Return True when *stream* is a TTY that likely understands ANSI codes."""
    is_tty = hasattr(stream, "isatty") and stream.isatty()  # type: ignore[union-attr]
    no_colour = os.getenv("NO_COLOR", "").strip()
    return is_tty and not no_colour


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def get_logger(
    name: str,
    level: Optional[str] = None,
    log_file: Optional[str | Path] = None,
) -> logging.Logger:
    """Return a logger with console and rotating file handlers.

    The logger is cached by *name*: calling this function again with the same
    name returns the already-configured instance without adding duplicate
    handlers.

    Args:
        name:     Logger name — use ``__name__`` in application modules.
        level:    Override the log level ('DEBUG', 'INFO', 'WARNING', 'ERROR',
                  'CRITICAL').  Defaults to the ``LOG_LEVEL`` env var; falls
                  back to ``'DEBUG'`` when ``DEBUG=true``, otherwise ``'INFO'``.
        log_file: Path to the rotating log file.  Defaults to
                  ``data/logs/<name>.log`` (``/`` replaced with ``.``).

    Returns:
        A configured :class:`logging.Logger`.

    Example::

        from src.logger import get_logger

        log = get_logger(__name__)
        log.info("Evaluation started", extra={"run_id": "abc123"})
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if the logger was already configured.
    if logger.handlers:
        return logger

    # ---- resolve level -------------------------------------------------- #
    if level is None:
        debug_env = os.getenv("DEBUG", "false").lower() == "true"
        level = os.getenv("LOG_LEVEL", "DEBUG" if debug_env else "INFO").upper()

    numeric_level = getattr(logging, level, logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    # ---- console handler ------------------------------------------------ #
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)

    if _supports_colour(sys.stdout):
        console_fmt = _ColourFormatter(fmt=_PLAIN_FMT, datefmt=_DATE_FMT)
    else:
        console_fmt = logging.Formatter(fmt=_PLAIN_FMT, datefmt=_DATE_FMT)

    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    # ---- file handler --------------------------------------------------- #
    if log_file is None:
        safe_name = name.replace("/", ".").replace("\\", ".")
        log_file = _LOG_DIR / f"{safe_name}.log"

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = RotatingFileHandler(
        filename=log_path,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(
        logging.Formatter(fmt=_PLAIN_FMT, datefmt=_DATE_FMT)
    )
    logger.addHandler(file_handler)

    return logger
