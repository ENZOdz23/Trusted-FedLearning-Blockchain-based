"""Logger setup shared by the whole project."""

import logging


def get_logger(name: str) -> logging.Logger:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO,
                            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
                            datefmt="%H:%M:%S")
    return logging.getLogger(f"flchain.{name}")
