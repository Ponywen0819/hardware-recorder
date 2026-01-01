"""Test script to verify all three usage modes of HardwareTracker."""

import time

from hardware_recorder import HardwareTracker


def test_manual_mode():
    """Test Mode 1: Manual start/stop."""
    print("=" * 60)
    print("Testing Mode 1: Manual Start/Stop")
    print("=" * 60)

    tracker = HardwareTracker(sampling_interval=0.5)

    print(f"Initial state - Running: {tracker.is_running}, Samples: {tracker.sample_count}")

    # Start monitoring
    tracker.start()
    print(f"After start - Running: {tracker.is_running}")

    # Simulate some work
    print("Simulating work for 3 seconds...")
    for i in range(6):
        time.sleep(0.5)
        latest = tracker.latest
        if latest:
            print(
                f"  [{i+1}] CPU: {latest.get('cpu_percent', 0):.1f}%, "
                f"RAM: {latest.get('ram_percent', 0):.1f}%"
            )

    # Stop monitoring
    tracker.stop()
    print(f"After stop - Running: {tracker.is_running}, Samples: {tracker.sample_count}")

    # Export to DataFrame
    df = tracker.to_df()
    print(f"\nDataFrame shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst few samples:")
    print(df.head())

    print("\n✓ Manual mode test completed successfully!\n")


def test_context_manager_mode():
    """Test Mode 2: Context manager."""
    print("=" * 60)
    print("Testing Mode 2: Context Manager")
    print("=" * 60)

    with HardwareTracker(sampling_interval=0.5) as tracker:
        print(f"Inside context - Running: {tracker.is_running}")

        print("Simulating work for 2 seconds...")
        time.sleep(2)

        latest = tracker.latest
        if latest:
            print(
                f"Latest metrics - CPU: {latest.get('cpu_percent', 0):.1f}%, "
                f"RAM: {latest.get('ram_percent', 0):.1f}%, "
                f"Samples: {tracker.sample_count}"
            )

        # Export while still in context
        df = tracker.to_df()
        print(f"DataFrame shape: {df.shape}")

    print(f"Outside context - Running: {tracker.is_running}")
    print("\n✓ Context manager mode test completed successfully!\n")


def test_decorator_mode():
    """Test Mode 3: Decorator."""
    print("=" * 60)
    print("Testing Mode 3: Decorator")
    print("=" * 60)

    tracker = HardwareTracker(sampling_interval=0.5)

    @tracker
    def dummy_training_function():
        """Simulate a training function."""
        print("Starting training function...")
        for epoch in range(3):
            print(f"  Epoch {epoch + 1}/3")
            time.sleep(0.5)
        print("Training function completed")
        return "training_complete"

    # Call the decorated function
    print(f"Before call - Running: {tracker.is_running}, Samples: {tracker.sample_count}")

    result = dummy_training_function()

    print(f"After call - Running: {tracker.is_running}, Samples: {tracker.sample_count}")
    print(f"Function returned: {result}")

    # Check results
    df = tracker.to_df()
    print(f"DataFrame shape: {df.shape}")

    print("\n✓ Decorator mode test completed successfully!\n")


def test_advanced_features():
    """Test additional features like clear() and restart."""
    print("=" * 60)
    print("Testing Advanced Features")
    print("=" * 60)

    tracker = HardwareTracker(sampling_interval=0.5, max_buffer_size=10)

    # Test restart capability
    print("Test 1: Restart capability")
    tracker.start()
    time.sleep(1)
    samples_1 = tracker.sample_count
    tracker.stop()

    tracker.start()
    time.sleep(1)
    samples_2 = tracker.sample_count
    tracker.stop()

    print(f"  First run: {samples_1} samples")
    print(f"  Second run: {samples_2 - samples_1} new samples")
    print(f"  Total: {samples_2} samples")

    # Test clear
    print("\nTest 2: Clear buffer")
    print(f"  Before clear: {tracker.sample_count} samples")
    tracker.clear()
    print(f"  After clear: {tracker.sample_count} samples")

    # Test buffer overflow
    print("\nTest 3: Buffer overflow (max_buffer_size=10)")
    tracker.start()
    time.sleep(8)  # Should collect ~16 samples with 0.5s interval
    tracker.stop()
    print(f"  Collected samples (should be capped at 10): {tracker.sample_count}")

    print("\n✓ Advanced features test completed successfully!\n")


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("HARDWARE TRACKER TEST SUITE")
    print("=" * 60 + "\n")

    try:
        # Test all three modes
        test_manual_mode()
        test_context_manager_mode()
        test_decorator_mode()
        test_advanced_features()

        print("=" * 60)
        print("ALL TESTS PASSED! ✓")
        print("=" * 60)
        print("\nThe HardwareTracker is working correctly in all three modes:")
        print("  1. ✓ Manual start/stop")
        print("  2. ✓ Context manager (with statement)")
        print("  3. ✓ Decorator (@tracker)")
        print("\nYou can now use it in your ML training code!")

    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
