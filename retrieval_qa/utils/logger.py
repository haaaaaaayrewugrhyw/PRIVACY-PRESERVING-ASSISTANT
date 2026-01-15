"""
retrieval_qa/utils/logger.py
----------------------------
Centralized logging utility for the Retrieval-QA module.

Features:
    - Logs to both console and rotating file
    - Supports different log levels (default: INFO)
    - No dependency on settings.py (avoids circular imports)
    - Automatically creates log directory if missing
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logger(
    name: str = "retrieval_qa",
    log_dir: str = "logs/retrieval_qa",
    log_file: str = "retrieval_qa.log",
    level: str = "INFO",
) -> logging.Logger:
    """
    Create and configure a logger for the Retrieval-QA module.

    Args:
        name (str): Logger name (usually module name).
        log_dir (str): Directory to store logs.
        log_file (str): Log file name.
        level (str): Logging level (DEBUG, INFO, WARNING, ERROR).
    
    Returns:
        logging.Logger: Configured logger instance.
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    log_file_path = log_path / log_file

    logger = logging.getLogger(name)
    if logger.hasHandlers():
        return logger  # Prevent duplicate handlers

    # Determine logging level
    level = getattr(logging, level.upper(), logging.INFO)

    # Log format
    log_format = (
        "%(asctime)s | %(levelname)-8s | %(name)s | "
        "%(filename)s:%(lineno)d | %(message)s"
    )
    formatter = logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")

    # File handler (rotating)
    file_handler = RotatingFileHandler(
        log_file_path,
        maxBytes=5 * 1024 * 1024,  # 5 MB per file
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # Attach handlers
    logger.setLevel(level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info("Logger initialized for module: %s", name)
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Convenience function to get or create a logger with default settings.
    """
    return setup_logger(name)


# ---------------------------------------------------------------------
# Create a default system logger at import time
# ---------------------------------------------------------------------
logger = setup_logger("retrieval_qa.system")

if __name__ == "__main__":
    # Self-test
    logger.info("Retrieval-QA logging system initialized successfully.")
    logger.debug("Debug mode active.")
    logger.warning("This is a sample warning for validation.")
