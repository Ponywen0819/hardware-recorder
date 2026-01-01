# Hardware Recorder

Real-time GPU and system hardware monitoring for ML training with a clean, thread-safe Python API.

## Features

- **NVIDIA GPU Monitoring**: Temperature, memory usage, utilization, power consumption
- **System Monitoring**: CPU usage, RAM usage
- **Three Usage Modes**: Manual start/stop, context manager, and decorator
- **Thread-Safe**: Background daemon thread for non-blocking monitoring
- **Pandas Integration**: Export collected metrics to DataFrame for analysis
- **Production Ready**: Graceful error handling, configurable buffer management

## Installation

```bash
pip install -e .
```

Or with uv:

```bash
uv pip install -e .
```

## Quick Start

```python
from hardware_recorder import HardwareTracker
import time

# Create tracker
tracker = HardwareTracker(sampling_interval=1.0)

# Start monitoring
tracker.start()

# Your training code here
time.sleep(5)

# Check latest metrics
latest = tracker.latest
print(f"GPU Temp: {latest['gpu_0_temperature_c']}°C")
print(f"GPU Memory: {latest['gpu_0_memory_percent']:.1f}%")
print(f"CPU: {latest['cpu_percent']:.1f}%")
print(f"RAM: {latest['ram_percent']:.1f}%")

# Stop monitoring
tracker.stop()

# Export to DataFrame
df = tracker.to_df()
print(f"\nCollected {len(df)} samples")
print(df.head())

# Save to CSV
df.to_csv("hardware_metrics.csv", index=False)
```

## Usage Modes

### Mode 1: Manual Start/Stop

Best for fine-grained control over monitoring lifecycle.

```python
from hardware_recorder import HardwareTracker

tracker = HardwareTracker(sampling_interval=0.5)
tracker.start()

# Training code
for epoch in range(100):
    train_model()

    # Check latest metrics
    if tracker.latest['gpu_0_temperature_c'] > 80:
        print("Warning: GPU temperature high!")

tracker.stop()
df = tracker.to_df()
df.to_csv("training_metrics.csv")
```

### Mode 2: Context Manager

Best for automatic cleanup and scoped monitoring.

```python
from hardware_recorder import HardwareTracker

with HardwareTracker(sampling_interval=1.0) as tracker:
    # Training code
    train_model()

    # Access during training
    latest = tracker.latest
    print(f"Current GPU usage: {latest['gpu_0_utilization_percent']}%")

# Automatically stopped on exit
df = tracker.to_df()
```

### Mode 3: Decorator

Best for wrapping entire training functions.

```python
from hardware_recorder import HardwareTracker

tracker = HardwareTracker(sampling_interval=0.5)

@tracker
def train_model():
    # Training code
    for epoch in range(100):
        # ... training logic ...
        pass

# Automatically tracked
train_model()

# Analyze results
df = tracker.to_df()
print(f"Max GPU temperature: {df['gpu_0_temperature_c'].max()}°C")
print(f"Avg GPU utilization: {df['gpu_0_utilization_percent'].mean():.1f}%")
```

## Configuration

```python
tracker = HardwareTracker(
    sampling_interval=1.0,      # Seconds between samples
    max_buffer_size=10000,      # Maximum snapshots to store
    gpu_indices=None,           # Specific GPUs to monitor (None = all)
    track_cpu=True,             # Enable CPU monitoring
    track_ram=True,             # Enable RAM monitoring
    track_gpu=True,             # Enable GPU monitoring
)
```

## Metrics Collected

Each snapshot contains:

### Metadata
- `timestamp`: Unix timestamp (float)
- `timestamp_str`: ISO 8601 timestamp string

### CPU Metrics (if `track_cpu=True`)
- `cpu_percent`: CPU utilization percentage
- `cpu_count`: Number of CPU cores

### RAM Metrics (if `track_ram=True`)
- `ram_used_mb`: Used RAM in MB
- `ram_available_mb`: Available RAM in MB
- `ram_total_mb`: Total RAM in MB
- `ram_percent`: RAM usage percentage

### GPU Metrics (if `track_gpu=True` and available)

For each GPU (indexed as `gpu_0_`, `gpu_1_`, etc.):
- `gpu_0_name`: GPU model name
- `gpu_0_temperature_c`: Temperature in Celsius
- `gpu_0_memory_used_mb`: Used GPU memory in MB
- `gpu_0_memory_total_mb`: Total GPU memory in MB
- `gpu_0_memory_percent`: GPU memory usage percentage
- `gpu_0_utilization_percent`: GPU utilization percentage
- `gpu_0_power_usage_w`: Power consumption in watts

## Multi-GPU Support

```python
# Monitor all GPUs
tracker = HardwareTracker()

# Monitor specific GPUs
tracker = HardwareTracker(gpu_indices=[0, 2])  # Only GPUs 0 and 2
```

## Data Analysis Examples

```python
import matplotlib.pyplot as plt

# Collect metrics
with HardwareTracker() as tracker:
    train_model()

df = tracker.to_df()

# Plot GPU temperature over time
plt.figure(figsize=(12, 4))
plt.plot(df['timestamp'], df['gpu_0_temperature_c'])
plt.xlabel('Time')
plt.ylabel('GPU Temperature (°C)')
plt.title('GPU Temperature During Training')
plt.savefig('gpu_temp.png')

# Summary statistics
print("\nGPU Statistics:")
print(f"Max temperature: {df['gpu_0_temperature_c'].max():.1f}°C")
print(f"Avg temperature: {df['gpu_0_temperature_c'].mean():.1f}°C")
print(f"Max memory usage: {df['gpu_0_memory_percent'].max():.1f}%")
print(f"Avg GPU utilization: {df['gpu_0_utilization_percent'].mean():.1f}%")
```

## Error Handling

The tracker handles errors gracefully:

```python
from hardware_recorder import HardwareTracker, GPUNotAvailableError

try:
    tracker = HardwareTracker()
except GPUNotAvailableError:
    # GPU not available, but CPU/RAM monitoring still works
    tracker = HardwareTracker(track_gpu=False)
```

If GPU drivers are not available, the tracker will log a warning and continue with CPU/RAM monitoring only.

## Advanced Features

### Access Latest Metrics in Real-Time

```python
with HardwareTracker(sampling_interval=0.5) as tracker:
    for batch in data_loader:
        output = model(batch)

        # Check metrics
        latest = tracker.latest
        if latest and latest['gpu_0_temperature_c'] > 85:
            print("WARNING: GPU temperature critical!")
            break
```

### Clear Buffer

```python
tracker.start()
train_phase_1()

# Clear metrics from phase 1
tracker.clear()

train_phase_2()
tracker.stop()

# DataFrame only contains phase 2 metrics
df = tracker.to_df()
```

### Check Tracker Status

```python
tracker = HardwareTracker()

print(f"Running: {tracker.is_running}")  # False
print(f"Samples: {tracker.sample_count}")  # 0

tracker.start()
time.sleep(2)

print(f"Running: {tracker.is_running}")  # True
print(f"Samples: {tracker.sample_count}")  # ~2
```

## Requirements

- Python 3.10+
- NVIDIA GPU with drivers (for GPU monitoring)
- Dependencies:
  - `nvidia-ml-py>=12.535.133` (NVIDIA GPU monitoring)
  - `psutil>=5.9.0` (CPU/RAM monitoring)
  - `pandas>=2.0.0` (DataFrame export)

## Troubleshooting

### GPU Not Detected

If you see a warning about GPU not being available:

1. Check NVIDIA drivers are installed: `nvidia-smi`
2. Ensure `nvidia-ml-py` is installed: `pip install nvidia-ml-py`
3. The tracker will continue with CPU/RAM monitoring only

### High CPU Overhead

If `sampling_interval` is too small (< 0.1s), you may see high CPU usage:

```python
# Use a reasonable interval
tracker = HardwareTracker(sampling_interval=1.0)  # Good
# tracker = HardwareTracker(sampling_interval=0.01)  # Too fast!
```

### Memory Usage

The buffer stores up to `max_buffer_size` snapshots (~500 bytes each):

```python
# Default: 10,000 samples (~5 MB)
tracker = HardwareTracker(max_buffer_size=10000)

# For long training runs
tracker = HardwareTracker(max_buffer_size=100000)  # ~50 MB
```

Old samples are automatically evicted (FIFO) when the buffer is full.

## License

MIT

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
