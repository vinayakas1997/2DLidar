import serial
import numpy as np
import sys
import os
import torch

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'dr_spaam'))
sys.path.insert(0, os.path.dirname(__file__))

from dr_spaam.detector import Detector
from data_parsing import find_packets, parse_packet

# Check CUDA availability
HAS_CUDA = torch.cuda.is_available()
print(f"CUDA available: {HAS_CUDA}")

# Configuration
SERIAL_PORT = 'COM3'  # Change to your LD19 serial port
SERIAL_BAUDRATE = 230400
CHECKPOINT_PATH = os.path.join(
    os.path.dirname(__file__),
    '..',
    'self_supervised_person_detection',
    'ckpt_jrdb_ann_dr_spaam_e20.pth'
)

# Intensity filtering thresholds (from LD19 documentation)
INTENSITY_MIN = 15     # Filter glass reflections and noise
INTENSITY_MAX = 250    # Filter mirror saturation

# Initialize detector
print("Loading DR-SPAAM detector...")
detector = Detector(
    CHECKPOINT_PATH,
    model="DR-SPAAM",
    gpu=HAS_CUDA,
    panoramic_scan=True  # LD19 covers 360°
)
detector.set_laser_fov(360)  # Set field of view to 360 degrees
print("Detector loaded successfully!")

def apply_intensity_filter(distances, intensities):
    """
    Filter distances by intensity.
    Invalid readings:
    - intensity == 0: no return (glass, air)
    - intensity < 15: weak signal (glass, noise)
    - intensity > 250: mirror saturation
    """
    filtered = distances.copy()
    for i, intensity in enumerate(intensities):
        if intensity == 0 or intensity < INTENSITY_MIN or intensity > INTENSITY_MAX:
            filtered[i] = 0.0  # Mark as invalid
    return filtered


def resample_scan(angles, distances, target_size=1091):
    """
    Resample scan to target size using linear interpolation.
    Matches the exact angles to target linearly spaced angles from 0 to 360.
    Model was trained on 1091 points (JackRabbot dataset).
    """
    if len(distances) == target_size and len(angles) == target_size:
        # Check if already linearly spaced (rare in physical sensors)
        return np.array(distances)

    # Sort arrays by angle to ensure monotonically increasing x-axis for interpolation
    idx = np.argsort(angles)
    sorted_angles = np.array(angles)[idx]
    sorted_distances = np.array(distances)[idx]

    # Create target angles
    target_angles = np.linspace(0, 360, target_size, endpoint=False)

    # Extend bounds to handle [last_angle -> 360] gap
    scan_extended = np.concatenate([sorted_distances, [sorted_distances[0]]])
    angles_extended = np.concatenate([sorted_angles, [360.0]])

    resampled_distances = np.interp(target_angles, angles_extended, scan_extended)

    return resampled_distances

def run_detection_loop():
    """Continuous detection loop reading from LD19 sensor."""
    try:
        ser = serial.Serial(SERIAL_PORT, SERIAL_BAUDRATE, timeout=1)
        print(f"Connected to {SERIAL_PORT} at {SERIAL_BAUDRATE} baud")
        print(f"Intensity filter: {INTENSITY_MIN} <= intensity <= {INTENSITY_MAX}")

        buffer = bytearray()
        frame_count = 0

        # Accumulate scan data
        all_angles = []
        all_distances = []
        last_end_angle = 0
        min_coverage = 180  # degrees - require at least this much coverage before detecting

        while True:
            # Read data from serial
            data = ser.read(1024)
            if not data:
                continue

            buffer.extend(data)

            # Extract complete packets
            packets = find_packets(buffer)

            if len(packets) > 0:
                # Keep only leftover bytes
                buffer = buffer[len(packets) * 47:]

                # Process each packet
                for pkt in packets:
                    result = parse_packet(pkt)
                    if result[0] is None:
                        continue

                    angles, distances, intensities = result

                    # Apply intensity filter
                    distances = apply_intensity_filter(distances, intensities)

                    # Accumulate angles and distances
                    all_angles.extend(angles)
                    all_distances.extend(distances)

                    current_end_angle = angles[-1]

                    # Check if we've completed a full scan (360° coverage)
                    # When end_angle < last_end_angle, we've wrapped around
                    if current_end_angle < last_end_angle and len(all_distances) > min_coverage * 1.5:
                        frame_count += 1

                        # Run detection on accumulated scan
                        scan_array = np.array(all_distances)

                        # Resample to 1091 points (model was trained on JackRabbot dataset)
                        scan_resampled = resample_scan(all_angles, scan_array, target_size=1091)

                        dets_xy, dets_cls, instance_mask = detector(scan_resampled)

                        # Filter detections by confidence threshold
                        confidence_threshold = 0.5
                        cls_mask = dets_cls > confidence_threshold

                        detections = dets_xy[cls_mask]
                        confidences = dets_cls[cls_mask]

                        # Print results
                        print(f"\n--- Scan {frame_count} (360° complete) ---")
                        print(f"Points in scan: {len(all_distances)}")
                        print(f"Valid readings (intensity OK): {np.count_nonzero(scan_array)}")
                        print(f"Number of detections: {len(detections)}")

                        if len(detections) > 0:
                            print("Detections (x, y in meters):")
                            for i, (det, conf) in enumerate(zip(detections, confidences)):
                                print(f"  [{i+1}] Position: ({det[0]:.3f}m, {det[1]:.3f}m), Confidence: {conf:.3f}")
                        else:
                            print("No detections found")

                        # Reset for next scan
                        all_angles = []
                        all_distances = []

                    last_end_angle = current_end_angle

    except KeyboardInterrupt:
        print("\n\nStopping detection...")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if 'ser' in locals():
            ser.close()
            print("Serial connection closed")


def test_with_sample_data():
    """Test detection with sample LD19 data."""
    print("\n=== Testing with sample data ===")
    print(f"Intensity filter: {INTENSITY_MIN} <= intensity <= {INTENSITY_MAX}")

    # Sample LD19 hex data (from 02data_parsing.py)
    raw_hex = (
        "0000000000000000000000000000da2c8612fc542cec0d222d00000000000000"
        "000000000000000012011512011e1501281c013325014330016641017f353088"
        "122f542cec0d5c305a019bd101bad301c0d501c3d401c6d001c7c901c9c701cc"
        "c301d0c1"
    )

    raw_bytes = bytearray.fromhex(raw_hex)
    packets = find_packets(raw_bytes)

    print(f"Found {len(packets)} packets\n")

    frame_count = 0
    for idx, pkt in enumerate(packets):
        result = parse_packet(pkt)

        if result[0] is None:
            continue

        angles, distances, intensities = result
        frame_count += 1

        print(f"--- Packet {idx+1} ---")
        print(f"Start angle: {angles[0]:.2f}°")
        print(f"End angle: {angles[-1]:.2f}°")
        print(f"Raw distances (m): {np.round(distances, 3)}")
        print(f"Intensities: {intensities}")

        # Apply intensity filter
        filtered_distances = apply_intensity_filter(distances, intensities)
        print(f"Filtered distances (m): {np.round(filtered_distances, 3)}")
        print(f"Valid points after intensity filter: {np.count_nonzero(filtered_distances)}")

        # Resample to 1091 points (model was trained on JackRabbot dataset)
        resampled_distances = resample_scan(angles, filtered_distances, target_size=1091)

        # Run detection
        dets_xy, dets_cls, instance_mask = detector(resampled_distances)

        # Filter by confidence
        confidence_threshold = 0.5
        cls_mask = dets_cls > confidence_threshold
        detections = dets_xy[cls_mask]
        confidences = dets_cls[cls_mask]

        print(f"Number of detections: {len(detections)}")

        if len(detections) > 0:
            print("Detections (x, y in meters):")
            for i, (det, conf) in enumerate(zip(detections, confidences)):
                print(f"  [{i+1}] Position: ({det[0]:.3f}m, {det[1]:.3f}m), Confidence: {conf:.3f}")
        else:
            print("No detections found")

        print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DR-SPAAM person detection with LD19 LiDAR")
    parser.add_argument('--test', action='store_true', help='Test with sample data instead of serial input')
    parser.add_argument('--port', type=str, default=SERIAL_PORT, help='Serial port (default: COM3)')

    args = parser.parse_args()

    if args.test:
        test_with_sample_data()
    else:
        SERIAL_PORT = args.port
        run_detection_loop()
