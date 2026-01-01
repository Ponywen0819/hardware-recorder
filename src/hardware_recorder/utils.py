"""Utility functions for hardware recorder."""

import logging
from typing import Any

import pandas as pd

from .exceptions import InvalidConfigurationError

logger = logging.getLogger(__name__)


def validate_sampling_interval(interval: float) -> None:
    """
    Validate sampling interval parameter.

    Args:
        interval: Sampling interval in seconds

    Raises:
        InvalidConfigurationError: If interval is invalid
    """
    if interval <= 0:
        raise InvalidConfigurationError(
            f"sampling_interval must be positive, got {interval}"
        )
    if interval < 0.1:
        logger.warning(
            f"sampling_interval={interval} is very small and may cause high CPU overhead"
        )


def validate_max_buffer_size(size: int) -> None:
    """
    Validate max buffer size parameter.

    Args:
        size: Maximum buffer size

    Raises:
        InvalidConfigurationError: If buffer size is invalid
    """
    if size <= 0:
        raise InvalidConfigurationError(f"max_buffer_size must be positive, got {size}")
    if size > 1_000_000:
        estimated_mb = size * 500 / 1024 / 1024
        logger.warning(
            f"max_buffer_size={size} is very large and may use "
            f"significant memory (~{estimated_mb:.1f} MB)"
        )


def format_bytes(bytes_value: float) -> str:
    """
    Format bytes to human-readable string.

    Args:
        bytes_value: Number of bytes

    Returns:
        Human-readable string (e.g., "1.5 GB", "512.0 MB")
    """
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if bytes_value < 1024.0:
            return f"{bytes_value:.1f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.1f} PB"


def format_temperature(celsius: float) -> str:
    """
    Format temperature with units.

    Args:
        celsius: Temperature in Celsius

    Returns:
        Formatted temperature string (e.g., "72.0°C")
    """
    return f"{celsius:.1f}°C"


def create_dataframe(snapshots: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Convert list of snapshot dictionaries to pandas DataFrame.

    Args:
        snapshots: List of hardware snapshots

    Returns:
        DataFrame with snapshots as rows
    """
    if not snapshots:
        return pd.DataFrame()
    return pd.DataFrame(snapshots)
