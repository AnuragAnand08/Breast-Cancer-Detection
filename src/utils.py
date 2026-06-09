"""
utils.py
========
Shared utility functions: logging setup, directory creation,
timing decorators, and result formatting.
"""

import os
import time
import logging
import functools
import numpy as np
import pandas as pd
from datetime import datetime


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return a root logger with consistent formatting."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger()


def ensure_dirs(*paths: str) -> None:
    """Create directories if they don't exist."""
    for path in paths:
        os.makedirs(path, exist_ok=True)


def timer(func):
    """Decorator that logs function execution time."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t0     = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - t0
        logging.getLogger(func.__module__).info(
            f"{func.__name__} completed in {elapsed:.2f}s"
        )
        return result
    return wrapper


def print_banner(title: str, width: int = 60) -> None:
    """Print a formatted section banner to stdout."""
    border = "═" * (width - 2)
    print(f"\n╔{border}╗")
    print(f"║  {title.center(width - 4)}  ║")
    print(f"╚{border}╝\n")


def format_metrics(metrics: dict, model_name: str = "") -> str:
    """Return a formatted string of evaluation metrics."""
    header = f"── {model_name} ──" if model_name else "── Metrics ──"
    lines  = [header]
    for k, v in metrics.items():
        lines.append(f"  {k:<12}: {v:.4f}")
    return "\n".join(lines)


def get_timestamp() -> str:
    """Return current timestamp as a filesystem-safe string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_summary(summary_df: pd.DataFrame, path: str) -> None:
    """Save a metrics summary DataFrame to CSV."""
    ensure_dirs(os.path.dirname(path))
    summary_df.to_csv(path)
    logging.getLogger(__name__).info(f"Summary saved to {path}")
