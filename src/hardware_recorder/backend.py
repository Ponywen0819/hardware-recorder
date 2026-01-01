"""Hardware abstraction layer for GPU and system monitoring."""

import logging
import time
from datetime import datetime, timezone
from typing import Any

import psutil

from .exceptions import GPUNotAvailableError

logger = logging.getLogger(__name__)

# Try to import NVML, but don't fail if it's not available
try:
    from pynvml import (
        NVMLError,
        nvmlDeviceGetCount,
        nvmlDeviceGetHandleByIndex,
        nvmlDeviceGetMemoryInfo,
        nvmlDeviceGetName,
        nvmlDeviceGetPowerUsage,
        nvmlDeviceGetTemperature,
        nvmlDeviceGetUtilizationRates,
        nvmlInit,
        nvmlShutdown,
        NVML_TEMPERATURE_GPU,
    )

    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False
    logger.warning("pynvml not available - GPU monitoring will be disabled")


class SystemBackend:
    """System monitoring backend using psutil."""

    @staticmethod
    def get_cpu_snapshot() -> dict[str, Any]:
        """
        Get CPU usage snapshot.

        Returns:
            Dictionary with cpu_percent and cpu_count
        """
        return {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "cpu_count": psutil.cpu_count(),
        }

    @staticmethod
    def get_ram_snapshot() -> dict[str, Any]:
        """
        Get RAM usage snapshot.

        Returns:
            Dictionary with RAM metrics in MB and percentage
        """
        ram = psutil.virtual_memory()
        return {
            "ram_used_mb": ram.used / (1024 * 1024),
            "ram_available_mb": ram.available / (1024 * 1024),
            "ram_total_mb": ram.total / (1024 * 1024),
            "ram_percent": ram.percent,
        }


class GPUBackend:
    """GPU monitoring backend using NVML (NVIDIA Management Library)."""

    _instance: "GPUBackend | None" = None
    _initialized: bool = False
    _device_count: int = 0
    _device_handles: list[Any] = []

    def __new__(cls) -> "GPUBackend":
        """Singleton pattern for NVML initialization."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def initialize(self) -> None:
        """
        Initialize NVML and cache device handles.

        Raises:
            GPUNotAvailableError: If NVML initialization fails
        """
        if self._initialized:
            return

        if not NVML_AVAILABLE:
            raise GPUNotAvailableError(
                "pynvml module not available. Install with: pip install nvidia-ml-py"
            )

        try:
            nvmlInit()
            self._initialized = True
            self._device_count = nvmlDeviceGetCount()
            self._device_handles = [
                nvmlDeviceGetHandleByIndex(i) for i in range(self._device_count)
            ]
            logger.info(f"NVML initialized successfully with {self._device_count} GPU(s)")
        except NVMLError as e:
            raise GPUNotAvailableError(
                f"Failed to initialize NVIDIA GPU monitoring: {e}. "
                "Ensure NVIDIA drivers are installed and GPU is available."
            ) from e

    def shutdown(self) -> None:
        """Shutdown NVML safely."""
        if self._initialized and NVML_AVAILABLE:
            try:
                nvmlShutdown()
                self._initialized = False
                self._device_count = 0
                self._device_handles = []
                logger.info("NVML shutdown successfully")
            except Exception as e:
                logger.error(f"Error shutting down NVML: {e}")

    def get_device_count(self) -> int:
        """
        Get number of available GPUs.

        Returns:
            Number of NVIDIA GPUs detected
        """
        return self._device_count

    def get_gpu_snapshot(self, device_index: int = 0) -> dict[str, Any]:
        """
        Get snapshot of GPU metrics for a specific device.

        Args:
            device_index: GPU device index (0-based)

        Returns:
            Dictionary with GPU metrics

        Raises:
            IndexError: If device_index is out of range
            GPUNotAvailableError: If GPU is not initialized
        """
        if not self._initialized:
            raise GPUNotAvailableError("GPU backend not initialized. Call initialize() first.")

        if device_index >= self._device_count or device_index < 0:
            raise IndexError(
                f"GPU index {device_index} out of range. "
                f"Available GPUs: 0-{self._device_count - 1}"
            )

        try:
            handle = self._device_handles[device_index]

            # Get GPU name
            name = nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")

            # Get memory info
            mem_info = nvmlDeviceGetMemoryInfo(handle)
            memory_used_mb = mem_info.used / (1024 * 1024)
            memory_total_mb = mem_info.total / (1024 * 1024)
            memory_percent = (mem_info.used / mem_info.total) * 100

            # Get temperature
            temperature_c = float(nvmlDeviceGetTemperature(handle, NVML_TEMPERATURE_GPU))

            # Get utilization
            utilization = nvmlDeviceGetUtilizationRates(handle)
            utilization_percent = float(utilization.gpu)

            # Get power usage (in milliwatts, convert to watts)
            try:
                power_usage_mw = nvmlDeviceGetPowerUsage(handle)
                power_usage_w = power_usage_mw / 1000.0
            except NVMLError:
                # Some GPUs don't support power monitoring
                power_usage_w = 0.0

            # Note: Power limit requires different API call, setting to 0 for now
            power_limit_w = 0.0

            return {
                "name": name,
                "temperature_c": temperature_c,
                "memory_used_mb": memory_used_mb,
                "memory_total_mb": memory_total_mb,
                "memory_percent": memory_percent,
                "utilization_percent": utilization_percent,
                "power_usage_w": power_usage_w,
                "power_limit_w": power_limit_w,
            }
        except NVMLError as e:
            logger.error(f"Error getting GPU {device_index} snapshot: {e}")
            raise

    def __del__(self) -> None:
        """Cleanup NVML on destruction."""
        self.shutdown()


def get_hardware_snapshot(
    gpu_backend: GPUBackend | None = None,
    gpu_indices: list[int] | None = None,
    track_cpu: bool = True,
    track_ram: bool = True,
    track_gpu: bool = True,
) -> dict[str, Any]:
    """
    Unified snapshot function combining all hardware metrics.

    Args:
        gpu_backend: Initialized GPUBackend instance (optional)
        gpu_indices: List of GPU indices to monitor (None = all available)
        track_cpu: Enable CPU monitoring
        track_ram: Enable RAM monitoring
        track_gpu: Enable GPU monitoring

    Returns:
        Dictionary with all requested hardware metrics
    """
    # Create base snapshot with timestamp
    timestamp = time.time()
    snapshot: dict[str, Any] = {
        "timestamp": timestamp,
        "timestamp_str": datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(),
    }

    # Add CPU metrics
    if track_cpu:
        try:
            cpu_data = SystemBackend.get_cpu_snapshot()
            snapshot.update(cpu_data)
        except Exception as e:
            logger.error(f"Error collecting CPU metrics: {e}")

    # Add RAM metrics
    if track_ram:
        try:
            ram_data = SystemBackend.get_ram_snapshot()
            snapshot.update(ram_data)
        except Exception as e:
            logger.error(f"Error collecting RAM metrics: {e}")

    # Add GPU metrics
    if track_gpu and gpu_backend is not None:
        try:
            # Determine which GPUs to monitor
            if gpu_indices is None:
                gpu_indices = list(range(gpu_backend.get_device_count()))

            # Collect metrics for each GPU
            for idx in gpu_indices:
                try:
                    gpu_data = gpu_backend.get_gpu_snapshot(idx)
                    # Flatten GPU data with prefix
                    for key, value in gpu_data.items():
                        snapshot[f"gpu_{idx}_{key}"] = value
                except Exception as e:
                    logger.error(f"Error collecting GPU {idx} metrics: {e}")

        except Exception as e:
            logger.error(f"Error in GPU monitoring: {e}")

    return snapshot
