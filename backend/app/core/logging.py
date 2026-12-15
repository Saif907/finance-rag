from __future__ import annotations

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure clean timestamped pipeline logging and quiet noisy HTTP clients."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        root.setLevel(level)

    for noisy_logger in ("httpx", "httpx2", "httpcore", "openai", "openai._base_client"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
