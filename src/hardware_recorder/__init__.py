"""Hardware Recorder - Real-time GPU and system monitoring for ML training."""

from .core import HardwareTracker
from .exceptions import (
    GPUNotAvailableError,
    HardwareRecorderError,
    InvalidConfigurationError,
    TrackerNotRunningError,
)

__version__ = "0.1.0"
__all__ = [
    "HardwareTracker",
    "HardwareRecorderError",
    "GPUNotAvailableError",
    "InvalidConfigurationError",
    "TrackerNotRunningError",
]
