"""Custom exception classes for hardware recorder."""


class HardwareRecorderError(Exception):
    """Base exception for all hardware recorder errors."""

    pass


class GPUNotAvailableError(HardwareRecorderError):
    """Raised when NVIDIA GPU or drivers are not available."""

    pass


class InvalidConfigurationError(HardwareRecorderError):
    """Raised when invalid configuration parameters are provided."""

    pass


class TrackerNotRunningError(HardwareRecorderError):
    """Raised when operations require tracker to be running."""

    pass
