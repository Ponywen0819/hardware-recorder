"""Simple example demonstrating HardwareTracker usage."""

import time

from hardware_recorder import HardwareTracker


def simulate_training():
    """Simulate a simple training loop."""
    print("Training model...")
    for epoch in range(5):
        print(f"  Epoch {epoch + 1}/5")
        time.sleep(0.5)  # Simulate training work
    print("Training complete!")


def main():
    """Demonstrate all three usage modes."""

    print("\n" + "=" * 60)
    print("HARDWARE TRACKER - SIMPLE EXAMPLE")
    print("=" * 60 + "\n")

    # Example 1: Context Manager (Recommended)
    print("Example 1: Using Context Manager")
    print("-" * 60)

    with HardwareTracker(sampling_interval=0.5) as tracker:
        simulate_training()

        # Check final metrics
        latest = tracker.latest
        if latest:
            print(f"\nFinal metrics:")
            print(f"  CPU usage: {latest.get('cpu_percent', 0):.1f}%")
            print(f"  RAM usage: {latest.get('ram_percent', 0):.1f}%")
            if 'gpu_0_temperature_c' in latest:
                print(f"  GPU temp: {latest['gpu_0_temperature_c']:.1f}°C")
                print(f"  GPU memory: {latest['gpu_0_memory_percent']:.1f}%")
                print(f"  GPU util: {latest['gpu_0_utilization_percent']:.1f}%")

    # Export data
    df = tracker.to_df()
    print(f"\nCollected {len(df)} samples")

    # Display summary statistics
    if 'gpu_0_temperature_c' in df.columns:
        print(f"\nGPU Statistics:")
        print(f"  Max temperature: {df['gpu_0_temperature_c'].max():.1f}°C")
        print(f"  Avg temperature: {df['gpu_0_temperature_c'].mean():.1f}°C")
        print(f"  Max memory usage: {df['gpu_0_memory_percent'].max():.1f}%")
        print(f"  Avg GPU utilization: {df['gpu_0_utilization_percent'].mean():.1f}%")

    print(f"\nSystem Statistics:")
    print(f"  Max CPU usage: {df['cpu_percent'].max():.1f}%")
    print(f"  Avg CPU usage: {df['cpu_percent'].mean():.1f}%")
    print(f"  Max RAM usage: {df['ram_percent'].max():.1f}%")

    # Optionally save to CSV
    # df.to_csv("hardware_metrics.csv", index=False)
    # print("\nMetrics saved to hardware_metrics.csv")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
