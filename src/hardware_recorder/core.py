"""Core hardware tracker implementation."""

import functools
import logging
import threading
from typing import Any, Callable

import pandas as pd

from .backend import GPUBackend, get_hardware_snapshot
from .exceptions import GPUNotAvailableError, InvalidConfigurationError
from .utils import create_dataframe, validate_max_buffer_size, validate_sampling_interval

logger = logging.getLogger(__name__)


class HardwareTracker:
    """
    Thread-safe hardware monitoring tracker for NVIDIA GPUs and system resources.

    Supports three usage modes:
    1. Manual start/stop
    2. Context manager (with statement)
    3. Decorator (@tracker pattern)

    Example:
        # Mode 1: Manual
        tracker = HardwareTracker()
        tracker.start()
        train_model()
        tracker.stop()
        df = tracker.to_df()

        # Mode 2: Context Manager
        with HardwareTracker() as tracker:
            train_model()

        # Mode 3: Decorator
        tracker = HardwareTracker()
        @tracker
        def train_model():
            pass
    """

    def __init__(
        self,
        sampling_interval: float = 1.0,
        max_buffer_size: int = 10000,
        gpu_indices: list[int] | None = None,
        track_cpu: bool = True,
        track_ram: bool = True,
        track_gpu: bool = True,
    ):
        """
        Initialize hardware tracker.

        Args:
            sampling_interval: Seconds between samples (default: 1.0)
            max_buffer_size: Maximum snapshots to store (default: 10000)
            gpu_indices: Specific GPU indices to monitor (None = all)
            track_cpu: Enable CPU monitoring (default: True)
            track_ram: Enable RAM monitoring (default: True)
            track_gpu: Enable GPU monitoring (default: True)

        Raises:
            InvalidConfigurationError: If parameters are invalid
        """
        # Validate parameters
        validate_sampling_interval(sampling_interval)
        validate_max_buffer_size(max_buffer_size)

        # Store configuration
        self._sampling_interval = sampling_interval
        self._max_buffer_size = max_buffer_size
        self._gpu_indices = gpu_indices
        self._track_cpu = track_cpu
        self._track_ram = track_ram
        self._track_gpu = track_gpu

        # Initialize buffer and synchronization primitives
        self._buffer: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        # Initialize GPU backend if GPU tracking is enabled
        self._gpu_backend: GPUBackend | None = None
        if track_gpu:
            try:
                self._gpu_backend = GPUBackend()
                self._gpu_backend.initialize()
                logger.info("GPU backend initialized successfully")
            except GPUNotAvailableError as e:
                logger.warning(f"GPU monitoring disabled: {e}")
                self._gpu_backend = None
                self._track_gpu = False

        # Initialize CPU baseline for psutil
        if track_cpu:
            import psutil

            psutil.cpu_percent(interval=None)  # Initialize baseline

    def start(self) -> None:
        """
        Start background monitoring thread.

        Raises:
            InvalidConfigurationError: If tracker is already running
        """
        if self.is_running:
            raise InvalidConfigurationError("Tracker is already running")

        # Clear stop event (allows restart)
        self._stop_event.clear()

        # Create and start worker thread
        self._worker_thread = threading.Thread(
            target=self._sampling_loop, daemon=True, name="HardwareRecorderWorker"
        )
        self._worker_thread.start()
        logger.info(f"Hardware tracking started (interval={self._sampling_interval}s)")

    def stop(self) -> None:
        """Stop background monitoring thread gracefully."""
        if not self.is_running:
            return

        # Signal worker to stop
        self._stop_event.set()

        # Wait for worker to finish (with timeout)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            if self._worker_thread.is_alive():
                logger.warning("Worker thread did not stop within timeout")
            self._worker_thread = None

        logger.info("Hardware tracking stopped")

    def clear(self) -> None:
        """Clear all buffered snapshots (thread-safe)."""
        with self._lock:
            self._buffer.clear()
        logger.debug("Buffer cleared")

    def _sampling_loop(self) -> None:
        """Worker thread main loop (runs in background)."""
        logger.debug(f"Sampling loop started with interval={self._sampling_interval}")
        consecutive_errors = 0
        max_consecutive_errors = 10

        while not self._stop_event.is_set():
            try:
                # Collect hardware snapshot
                snapshot = get_hardware_snapshot(
                    gpu_backend=self._gpu_backend,
                    gpu_indices=self._gpu_indices,
                    track_cpu=self._track_cpu,
                    track_ram=self._track_ram,
                    track_gpu=self._track_gpu,
                )

                # Append to buffer (thread-safe)
                self._append_snapshot(snapshot)

                # Reset error counter on success
                consecutive_errors = 0

            except Exception as e:
                consecutive_errors += 1
                logger.error(f"Snapshot failed: {e}")

                if consecutive_errors >= max_consecutive_errors:
                    logger.critical(
                        f"Too many consecutive errors ({max_consecutive_errors}), "
                        "stopping monitoring thread."
                    )
                    break

            # Interruptible sleep
            self._stop_event.wait(self._sampling_interval)

        logger.debug("Sampling loop ended")

    def _append_snapshot(self, snapshot: dict[str, Any]) -> None:
        """
        Thread-safe append with FIFO buffer management.

        Args:
            snapshot: Hardware snapshot dictionary
        """
        with self._lock:
            self._buffer.append(snapshot)

            # FIFO eviction if buffer is full
            if len(self._buffer) > self._max_buffer_size:
                self._buffer.pop(0)

    @property
    def latest(self) -> dict[str, Any] | None:
        """
        Get most recent snapshot (thread-safe).

        Returns:
            Latest snapshot dictionary, or None if buffer is empty
        """
        with self._lock:
            if not self._buffer:
                return None
            # Return copy to prevent external modification
            return self._buffer[-1].copy()

    @property
    def is_running(self) -> bool:
        """
        Check if tracker is currently running.

        Returns:
            True if monitoring is active
        """
        return self._worker_thread is not None and self._worker_thread.is_alive()

    @property
    def sample_count(self) -> int:
        """
        Get current number of samples in buffer (thread-safe).

        Returns:
            Number of snapshots stored
        """
        with self._lock:
            return len(self._buffer)

    def to_df(self) -> pd.DataFrame:
        """
        Export all snapshots as pandas DataFrame (thread-safe).

        Returns:
            DataFrame with snapshots as rows
        """
        with self._lock:
            buffer_copy = self._buffer.copy()

        return create_dataframe(buffer_copy)

    def __enter__(self) -> "HardwareTracker":
        """
        Enter context manager, start tracking.

        Returns:
            Self for use in with statement
        """
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> bool:
        """
        Exit context manager, stop tracking.

        Args:
            exc_type: Exception type (if raised)
            exc_val: Exception value (if raised)
            exc_tb: Exception traceback (if raised)

        Returns:
            False (don't suppress exceptions)
        """
        self.stop()
        return False

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """
        Enable use as decorator.

        Args:
            func: Function to wrap with hardware tracking

        Returns:
            Wrapped function that tracks hardware during execution
        """

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            self.start()
            try:
                return func(*args, **kwargs)
            finally:
                self.stop()

        return wrapper
