"""
Centralized Logging Configuration

This module provides a centralized logging setup for the entire backend.
All modules should use get_logger() instead of logging.getLogger() directly.

ZDR / Confidentiality: In production we default to WARNING so that INFO/DEBUG
(which may contain user or request content) are not logged. ERROR and CRITICAL
are always included when level is WARNING and are never suppressed in production.
"""

import logging
import os
import sys
from typing import Optional


# Global flag to ensure logging is configured only once
_logging_configured = False

# Map LOG_LEVEL env to logging constants
_LOG_LEVEL_NAMES = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def configure_logging(level: Optional[int] = None) -> None:
    """
    Configure the root logger for the entire application.
    This should be called once at application startup.

    Production (ZDR): Default level is WARNING to avoid logging potentially
    sensitive INFO/DEBUG content. ERROR and CRITICAL are always logged in
    production (level is capped at ERROR so they are never dropped).

    Args:
        level: Logging level (default: from ENVIRONMENT and optional LOG_LEVEL)
    """
    global _logging_configured

    if _logging_configured:
        return

    env = os.getenv("ENVIRONMENT", "production")
    log_level_env = (os.getenv("LOG_LEVEL") or "").strip().upper()

    if level is not None:
        effective = level
    elif log_level_env in _LOG_LEVEL_NAMES:
        effective = _LOG_LEVEL_NAMES[log_level_env]
    else:
        effective = logging.WARNING if env == "production" else logging.INFO

    # In production, never set root level above ERROR so ERROR and CRITICAL
    # are always captured (critical for diagnostics; no confidential content).
    if env == "production" and effective > logging.ERROR:
        effective = logging.ERROR

    logging.basicConfig(
        level=effective,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stdout,
        force=True,
    )

    root_logger = logging.getLogger()

    # Dedicated stderr handler for ERROR and CRITICAL so they are always
    # visible (e.g. in container logs) even if stdout is buffered or filtered.
    if not any(getattr(h, "stream", None) is sys.stderr for h in root_logger.handlers):
        err_handler = logging.StreamHandler(sys.stderr)
        err_handler.setLevel(logging.ERROR)
        err_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        root_logger.addHandler(err_handler)

    _logging_configured = True

    # Message at WARNING so it appears when default production level is WARNING
    root_logger.log(
        max(logging.WARNING, effective),
        "Logging configured (level=%s); ERROR/CRITICAL always captured.",
        logging.getLevelName(effective),
    )


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Get a logger instance with the specified name.

    Args:
        name: Logger name (typically __name__ from the calling module)
              If None, returns the root logger

    Returns:
        logging.Logger: Configured logger instance
    """
    # Ensure logging is configured
    if not _logging_configured:
        configure_logging()

    # Get logger
    logger = logging.getLogger(name)

    # Ensure logger level is set to propagate to root
    logger.setLevel(logging.DEBUG)  # Set to DEBUG so root logger can filter
    logger.propagate = True

    return logger


def set_log_level(level: int) -> None:
    """
    Change the logging level for all loggers.
    In production, level is capped at ERROR so ERROR and CRITICAL are always captured.

    Args:
        level: New logging level (e.g., logging.DEBUG, logging.INFO)
    """
    env = os.getenv("ENVIRONMENT", "production")
    effective = level
    if env == "production" and effective > logging.ERROR:
        effective = logging.ERROR
    root_logger = logging.getLogger()
    root_logger.setLevel(effective)
    root_logger.log(
        max(logging.WARNING, effective),
        "Log level changed to %s (ERROR/CRITICAL always captured in production)",
        logging.getLevelName(effective),
    )


# Configure logging when this module is imported
configure_logging()
