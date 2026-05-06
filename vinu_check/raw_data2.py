import serial
import time

from data_parsing import find_packets, parse_packet

# LD19 serial (same as raw_data.py / integration)
PORT = "COM3"
BAUDRATE = 230400
READ_CHUNK = 1024

NUM_CYCLES = 10
# Same heuristic as integration.py / visualize_integration.py
MIN_COVERAGE_POINTS = int(180 * 1.5)


def main():
    ser = serial.Serial(port=PORT, baudrate=BAUDRATE, timeout=1)
    print(f"Connected to {PORT}. Collecting first {NUM_CYCLES} full scans...")
    print("Press Ctrl+C to abort\n")

    buffer = bytearray()
    all_angles = []
    all_distances = []
    cycle_packet_bytes = bytearray()
    last_end_angle = 0.0

    cycles_stored = []

    try:
        while len(cycles_stored) < NUM_CYCLES:
            raw = ser.read(READ_CHUNK)
            if not raw:
                continue

            buffer.extend(raw)
            packets = find_packets(buffer)
            if not packets:
                continue

            consumed = len(packets) * 47
            buffer = buffer[consumed:]

            for pkt in packets:
                result = parse_packet(pkt)
                if result[0] is None:
                    continue

                angles, distances, _intensities = result
                cycle_packet_bytes.extend(pkt)

                all_angles.extend(angles.tolist())
                all_distances.extend(distances.tolist())

                current_end_angle = float(angles[-1])

                if (
                    current_end_angle < last_end_angle
                    and len(all_distances) > MIN_COVERAGE_POINTS
                ):
                    cycles_stored.append(bytes(cycle_packet_bytes))
                    print(
                        f"Cycle {len(cycles_stored)}/{NUM_CYCLES}: "
                        f"{len(cycle_packet_bytes)} raw bytes, "
                        f"{len(all_distances)} points"
                    )
                    all_angles.clear()
                    all_distances.clear()
                    cycle_packet_bytes.clear()

                last_end_angle = current_end_angle

        lengths = [len(c) for c in cycles_stored]
        all_same = len(set(lengths)) == 1

        print("\n" + "=" * 60)
        print("Length check (raw bytes per cycle):", lengths)
        if all_same:
            print(f"All {NUM_CYCLES} cycles have the same length: {lengths[0]} bytes.")
        else:
            print("Lengths differ across cycles.")
        print("=" * 60)

        # Optional: keep data in memory as `cycles_stored` for further use
        time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        ser.close()
        print("Serial closed.")


if __name__ == "__main__":
    main()
