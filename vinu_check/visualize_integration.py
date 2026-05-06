import serial
import numpy as np
import matplotlib.pyplot as plt
import argparse
"""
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
)"""
from integration import apply_intensity_filter, resample_scan, detector, SERIAL_PORT, SERIAL_BAUDRATE, INTENSITY_MIN, INTENSITY_MAX
from data_parsing import find_packets, parse_packet

def polar_to_cartesian(distances, angles_deg):
    angles_rad = np.deg2rad(angles_deg)
    x = distances * np.cos(angles_rad)
    y = distances * np.sin(angles_rad)
    return x, y

def run_live_visualizer(port=SERIAL_PORT):
    try:
        ser = serial.Serial(port, SERIAL_BAUDRATE, timeout=1)
        print(f"Connected to {port} for LIVE visualization")
    except Exception as e:
        print(f"Could not connect to {port}: {e}")
        return

    plt.ion() # Interactive mode on
    fig, ax = plt.subplots(figsize=(8, 8))
    
    buffer = bytearray()
    all_angles = []
    all_distances = []
    last_end_angle = 0
    min_coverage = 180

    try:
        while True:
            data = ser.read(1024)
            if not data: continue
            buffer.extend(data)
            packets = find_packets(buffer)

            if len(packets) > 0:
                buffer = buffer[len(packets) * 47:]
                
                for pkt in packets:
                    result = parse_packet(pkt)
                    if result[0] is None: continue
                    angles, distances, intensities = result
                    filtered = apply_intensity_filter(distances, intensities)
                    
                    all_angles.extend(angles)
                    all_distances.extend(filtered)
                    
                    current_end_angle = angles[-1]

                    if current_end_angle < last_end_angle and len(all_distances) > min_coverage * 1.5:
                        # Full scan completed
                        resampled = resample_scan(all_angles, all_distances, target_size=1091)
                        dets_xy, dets_cls, instance_mask = detector(resampled)
                        
                        cls_mask = dets_cls > 0.5
                        detections = dets_xy[cls_mask]
                        confidences = dets_cls[cls_mask]
                        
                        x, y = polar_to_cartesian(np.array(all_distances), np.array(all_angles))
                        
                        # Plot updating
                        ax.clear()
                        ax.scatter(x, y, s=4, c='black', label="LiDAR points")
                        if len(detections) > 0:
                            ax.scatter(detections[:, 0], detections[:, 1], s=100, c='red', marker='X', label="Person Detections")
                            for dx, dy, conf in zip(detections[:, 0], detections[:, 1], confidences):
                                ax.text(dx + 0.1, dy + 0.1, f"{conf:.2f}", color='red', fontsize=10)
                                
                        ax.plot(0, 0, marker='^', color='green', markersize=10, label="Sensor")
                        ax.set_xlim(-5, 5)
                        ax.set_ylim(-5, 5)
                        ax.grid(True)
                        ax.axhline(0, color='gray', linestyle='--')
                        ax.axvline(0, color='gray', linestyle='--')
                        ax.legend()
                        ax.set_title(f"Live Scan ({len(all_distances)} pts) - {len(detections)} Detections")
                        
                        plt.draw()
                        plt.pause(0.001) # Small pause to allow matplotlib to render the GUI

                        all_angles = []
                        all_distances = []
                    
                    last_end_angle = current_end_angle
                    
    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        import traceback
        traceback.print_exc()
    finally:
        ser.close()
        plt.ioff()
        plt.show() # Keep window open when stopped

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=str, default=SERIAL_PORT, help="Serial port to read live LiDAR data from")
    args = parser.parse_args()
    run_live_visualizer(args.port)
