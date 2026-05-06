"""
LD19 LiDAR Parser
=================
Complete pipeline from raw serial bytes → DR-SPAAM input

Checkpoints:
    A → Find valid packet (header + CRC)
    B → Parse bytes → distances + angles + intensities
    C → Filter bad points using intensity
    D → Accumulate packets until full 360° rotation
    E → Resample to fixed size → ready for DR-SPAAM

Author: SOMIC CPS Department
"""

import serial
import numpy as np

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
SERIAL_PORT     = 'COM3'
SERIAL_BAUDRATE = 230400

HEADER          = 0x54      # every packet starts with this
VERLEN          = 0x2C      # every packet has this as second byte
PACKET_LEN      = 47        # total bytes per packet
NUM_POINTS      = 12        # measurement points per packet

INTENSITY_MIN   = 15        # below this = noise / glass → invalid
INTENSITY_MAX   = 250       # above this = mirror / saturation → invalid

TARGET_SIZE     = 1091      # DR-SPAAM JRDB model expects 1091 points

# CRC lookup table (official, complete version from LudovaTech)
CRC_TABLE = [
    0x00, 0x4d, 0x9a, 0xd7, 0x79, 0x34, 0xe3, 0xae, 0xf2, 0xbf, 0x68, 0x25,
    0x8b, 0xc6, 0x11, 0x5c, 0xa9, 0xe4, 0x33, 0x7e, 0xd0, 0x9d, 0x4a, 0x07,
    0x5b, 0x16, 0xc1, 0x8c, 0x22, 0x6f, 0xb8, 0xf5, 0x1f, 0x52, 0x85, 0xc8,
    0x66, 0x2b, 0xfc, 0xb1, 0xed, 0xa0, 0x77, 0x3a, 0x94, 0xd9, 0x0e, 0x43,
    0xb6, 0xfb, 0x2c, 0x61, 0xcf, 0x82, 0x55, 0x18, 0x44, 0x09, 0xde, 0x93,
    0x3d, 0x70, 0xa7, 0xea, 0x3e, 0x73, 0xa4, 0xe9, 0x47, 0x0a, 0xdd, 0x90,
    0xcc, 0x81, 0x56, 0x1b, 0xb5, 0xf8, 0x2f, 0x62, 0x97, 0xda, 0x0d, 0x40,
    0xee, 0xa3, 0x74, 0x39, 0x65, 0x28, 0xff, 0xb2, 0x1c, 0x51, 0x86, 0xcb,
    0x21, 0x6c, 0xbb, 0xf6, 0x58, 0x15, 0xc2, 0x8f, 0xd3, 0x9e, 0x49, 0x04,
    0xaa, 0xe7, 0x30, 0x7d, 0x88, 0xc5, 0x12, 0x5f, 0xf1, 0xbc, 0x6b, 0x26,
    0x7a, 0x37, 0xe0, 0xad, 0x03, 0x4e, 0x99, 0xd4, 0x7c, 0x31, 0xe6, 0xab,
    0x05, 0x48, 0x9f, 0xd2, 0x8e, 0xc3, 0x14, 0x59, 0xf7, 0xba, 0x6d, 0x20,
    0xd5, 0x98, 0x4f, 0x02, 0xac, 0xe1, 0x36, 0x7b, 0x27, 0x6a, 0xbd, 0xf0,
    0x5e, 0x13, 0xc4, 0x89, 0x63, 0x2e, 0xf9, 0xb4, 0x1a, 0x57, 0x80, 0xcd,
    0x91, 0xdc, 0x0b, 0x46, 0xe8, 0xa5, 0x72, 0x3f, 0xca, 0x87, 0x50, 0x1d,
    0xb3, 0xfe, 0x29, 0x64, 0x38, 0x75, 0xa2, 0xef, 0x41, 0x0c, 0xdb, 0x96,
    0x42, 0x0f, 0xd8, 0x95, 0x3b, 0x76, 0xa1, 0xec, 0xb0, 0xfd, 0x2a, 0x67,
    0xc9, 0x84, 0x53, 0x1e, 0xeb, 0xa6, 0x71, 0x3c, 0x92, 0xdf, 0x08, 0x45,
    0x19, 0x54, 0x83, 0xce, 0x60, 0x2d, 0xfa, 0xb7, 0x5d, 0x10, 0xc7, 0x8a,
    0x24, 0x69, 0xbe, 0xf3, 0xaf, 0xe2, 0x35, 0x78, 0xd6, 0x9b, 0x4c, 0x01,
    0xf4, 0xb9, 0x6e, 0x23, 0x8d, 0xc0, 0x17, 0x5a, 0x06, 0x4b, 0x9c, 0xd1,
    0x7f, 0x32, 0xe5, 0xa8
]


# ═══════════════════════════════════════════════════════════
# CHECKPOINT A — Find ALL valid packets in raw byte stream
# ═══════════════════════════════════════════════════════════

def checkpoint_A_find_all_packets(buffer: bytearray):
    """
    Search raw byte buffer and extract ALL valid LD19 packets at once.

    Why find ALL packets at once?
        When we read 256 bytes from serial, we get ~5 complete packets.
        Finding one at a time wastes the loop — better to find all in
        one pass and process them together.

    What we check for each candidate packet:
        1. byte[i+0] == 0x54  → header found
        2. byte[i+1] == 0x2C  → verlen confirmed
        3. enough bytes available (47 total)
        4. CRC matches        → packet not corrupted

    What happens to remaining bytes?
        If the last packet is incomplete (cut off mid-read),
        we keep those bytes in 'remaining' for the next serial read.
        NO bytes are lost!

    Example with 256 bytes:
        i=0:   54 2C...(47 bytes) CRC✅ → packet 1 added, i→47
        i=47:  54 2C...(47 bytes) CRC✅ → packet 2 added, i→94
        i=94:  54 2C...(47 bytes) CRC✅ → packet 3 added, i→141
        i=141: 54 2C...(47 bytes) CRC✅ → packet 4 added, i→188
        i=188: 54 2C...(47 bytes) CRC✅ → packet 5 added, i→235
        i=235: only 21 bytes left → incomplete → STOP
        remaining = last 21 bytes → kept for next read ✅

    Returns:
        packets   : list of valid 47-byte packets found (could be 0 to N)
        remaining : leftover bytes (incomplete packet) for next read
    """
    packets = []
    i       = 0

    while i <= len(buffer) - PACKET_LEN:

        # check 1: header byte
        if buffer[i] != HEADER:
            i += 1
            continue

        # check 2: verlen byte
        if buffer[i + 1] != VERLEN:
            i += 1
            continue

        # check 3: enough bytes for a full packet?
        if i + PACKET_LEN > len(buffer):
            break  # incomplete packet → stop and keep remaining

        # extract candidate packet
        candidate = bytes(buffer[i:i + PACKET_LEN])

        # check 4: CRC validation
        if not _validate_crc(candidate):
            i += 1  # bad CRC → not a real packet → slide forward
            continue

        # ✅ valid packet found — add to list
        packets.append(candidate)
        i += PACKET_LEN  # jump forward by exactly one packet length

    # keep remaining bytes for next serial read (no bytes lost!)
    remaining = bytearray(buffer[i:])

    return packets, remaining


def _validate_crc(packet: bytes) -> bool:
    """
    Calculate CRC over first 46 bytes and compare with byte 47.
    Uses the official CRC8 lookup table.

    packet[46] = received CRC from sensor
    calculated = our CRC over bytes 0-45
    """
    crc = 0
    for byte in packet[:46]:  # all bytes EXCEPT the last CRC byte
        crc = CRC_TABLE[(crc ^ byte) & 0xFF]
    return crc == packet[46]


# ═══════════════════════════════════════════════════════════
# CHECKPOINT B — Parse bytes → distances, angles, intensities
# ═══════════════════════════════════════════════════════════

def checkpoint_B_parse_packet(packet: bytes):
    """
    Decode one valid 47-byte packet into angles and measurements.

    Packet layout:
        byte  0     : header (0x54) — already validated
        byte  1     : verlen (0x2C) — already validated
        bytes 2-3   : speed in degrees/sec (little endian)
        bytes 4-5   : start angle in 0.01° units (little endian)
        bytes 6-41  : 12 × 3 bytes = [dist_low, dist_high, intensity]
        bytes 42-43 : end angle in 0.01° units (little endian)
        bytes 44-45 : timestamp in ms
        byte  46    : CRC — already validated

    Returns:
        angles      : list of 12 float angles in degrees
        distances   : list of 12 float distances in METERS
        intensities : list of 12 int intensity values (0-255)
        speed_hz    : rotation speed in Hz
    """
    # ── speed ──────────────────────────────────────────────
    speed_deg_per_sec = _read_uint16(packet, 2)
    speed_hz = speed_deg_per_sec / 360.0

    # ── start and end angle ────────────────────────────────
    # raw values are in 0.01° units → divide by 100 for degrees
    start_angle = _read_uint16(packet, 4) / 100.0
    end_angle   = _read_uint16(packet, 42) / 100.0

    # ── angle step (linear interpolation) ──────────────────
    # WRAPAROUND FIX: if end < start, we crossed 0° boundary
    # e.g. start=356°, end=3° → add 360 to end before subtracting
    if end_angle >= start_angle:
        step = (end_angle - start_angle) / (NUM_POINTS - 1)
    else:
        step = (360.0 + end_angle - start_angle) / (NUM_POINTS - 1)

    # ── 12 measurement points ──────────────────────────────
    angles      = []
    distances   = []
    intensities = []

    for i in range(NUM_POINTS):
        base = 6 + i * 3  # each point = 3 bytes, starting at byte 6

        # distance: 2 bytes little endian → mm → meters
        dist_mm  = _read_uint16(packet, base)
        dist_m   = dist_mm / 1000.0

        # intensity: 1 byte
        intensity = packet[base + 2]

        # angle: linear interpolation, wrap within 0-360°
        angle = (start_angle + step * i) % 360.0

        angles.append(angle)
        distances.append(dist_m)
        intensities.append(intensity)

    return angles, distances, intensities, speed_hz


def _read_uint16(data: bytes, index: int) -> int:
    """
    Read 2 bytes in little endian (LSB first, MSB second).
    e.g. bytes [5C, 30] → 0x305C = 12380
    """
    return (data[index + 1] << 8) | data[index]


# ═══════════════════════════════════════════════════════════
# CHECKPOINT C — Filter bad points using intensity
# ═══════════════════════════════════════════════════════════

def checkpoint_C_intensity_filter(distances: list, intensities: list) -> list:
    """
    Use intensity to decide if each distance reading is valid.

    Rules:
        intensity == 0          → no laser return → invalid
        intensity < INTENSITY_MIN (15)  → glass/noise → invalid
        intensity > INTENSITY_MAX (250) → mirror/saturation → invalid
        otherwise               → valid distance ✅

    Invalid points are replaced with 0.0 (DR-SPAAM ignores zeros
    as "no return" similar to DROW dataset's 29.96 magic value).

    Returns:
        filtered_distances : list of floats, 0.0 for invalid points
    """
    filtered = []
    for dist, intensity in zip(distances, intensities):

        # rule 1: no laser return at all
        if dist == 0.0:
            filtered.append(0.0)
            continue

        # rule 2: too weak → glass, transparent surface, or noise
        if intensity < INTENSITY_MIN:
            filtered.append(0.0)
            continue

        # rule 3: too strong → mirror or retroreflective tape
        if intensity > INTENSITY_MAX:
            filtered.append(0.0)
            continue

        # ✅ valid point
        filtered.append(dist)

    return filtered


# ═══════════════════════════════════════════════════════════
# CHECKPOINT D — Accumulate packets until full 360° rotation
# ═══════════════════════════════════════════════════════════

def checkpoint_D_is_full_rotation(last_end_angle: float,
                                   current_end_angle: float,
                                   total_points: int) -> bool:
    """
    Detect when one complete 360° rotation is finished.

    How we detect it:
        The sensor scans CLOCKWISE continuously.
        When it crosses from ~359° back to ~0°, one rotation is done.
        We detect this by checking:
            last_end_angle was HIGH (>300°) → near end of circle
            current_end_angle is LOW (<60°) → just crossed back to start

    Why >300 and <60?
        Gives a safe margin around the 359°→0° crossing.
        Avoids false triggers from small angle fluctuations elsewhere.

    Also check total_points > 350:
        Guard against triggering on partial scans at startup.

    Returns:
        True  → full rotation complete, send to DR-SPAAM
        False → still accumulating
    """
    wraparound_detected = (last_end_angle > 300.0 and current_end_angle < 60.0)
    enough_points       = (total_points > 350)

    return wraparound_detected and enough_points


# ═══════════════════════════════════════════════════════════
# CHECKPOINT E — Resample scan to fixed size for DR-SPAAM
# ═══════════════════════════════════════════════════════════

def checkpoint_E_prepare_for_drspaam(all_angles: list,
                                      all_distances: list,
                                      target_size: int = TARGET_SIZE) -> np.ndarray:
    """
    Convert accumulated scan points into a fixed-size numpy array
    that DR-SPAAM expects as input.

    What DR-SPAAM expects:
        - 1D numpy array of shape (target_size,)
        - distances in METERS
        - evenly spaced across 360° (one value per angle slot)
        - target_size=1091 for JRDB trained model

    How we do it:
        1. Create empty array of target_size slots (0° to 360°)
        2. Each slot = one angle position
        3. Place each measured distance into its matching slot
        4. Slots with no measurement remain 0.0

    Returns:
        scan_array : np.ndarray of shape (target_size,) in meters
    """
    # create empty array — 0.0 means no return (same as DROW dataset)
    scan_array = np.zeros(target_size, dtype=np.float32)

    if len(all_angles) == 0:
        return scan_array

    angles    = np.array(all_angles)
    distances = np.array(all_distances)

    # map each angle to its slot index
    # 0° → slot 0, 360° → slot target_size-1
    slot_indices = np.round(
        (angles / 360.0) * (target_size - 1)
    ).astype(int)

    # clip to valid range (safety)
    slot_indices = np.clip(slot_indices, 0, target_size - 1)

    # fill slots with distances
    # if multiple points fall in same slot → keep the last one
    for slot, dist in zip(slot_indices, distances):
        if dist > 0.0:  # only write valid distances
            scan_array[slot] = dist

    return scan_array


# ═══════════════════════════════════════════════════════════
# MAIN PIPELINE — Connect all checkpoints
# ═══════════════════════════════════════════════════════════

def run_pipeline():
    """
    Main loop connecting all checkpoints:

    Serial bytes
        → Checkpoint A: find valid packet
        → Checkpoint B: parse bytes → angles, distances, intensities
        → Checkpoint C: filter by intensity
        → Checkpoint D: accumulate until full 360° rotation
        → Checkpoint E: resample to fixed size
        → Ready for DR-SPAAM!
    """
    # open serial port
    ser = serial.Serial(SERIAL_PORT, SERIAL_BAUDRATE, timeout=1)
    print(f"Connected to {SERIAL_PORT} at {SERIAL_BAUDRATE} baud")
    print("Waiting for sensor to stabilize (2-3 seconds)...")

    # state variables
    buffer          = bytearray()   # raw incoming bytes
    all_angles      = []            # angles accumulated this rotation
    all_distances   = []            # filtered distances accumulated
    last_end_angle  = 0.0           # end angle of last packet
    scan_count      = 0             # how many full scans completed
    packet_count    = 0             # total packets received

    print("\nStarting scan accumulation...\n")

    try:
        while True:

            # ── read raw bytes from serial ──────────────────
            raw = ser.read(256)
            if not raw:
                continue
            buffer.extend(raw)

            # ════════════════════════════════════════════════
            # CHECKPOINT A: find ALL valid packets at once
            # ════════════════════════════════════════════════
            # one call finds ALL complete packets in 256 bytes
            # remaining bytes kept safely for next serial read
            packets, buffer = checkpoint_A_find_all_packets(buffer)

            print(f"  [A] Found {len(packets)} packets in this read "
                  f"({len(buffer)} bytes remaining for next read)")

            if len(packets) == 0:
                continue  # no complete packets yet → read more bytes

            # ── process each packet one by one ─────────────
            for packet in packets:
                packet_count += 1

                # ════════════════════════════════
                # CHECKPOINT B: parse packet
                # ════════════════════════════════
                angles, distances, intensities, speed_hz = checkpoint_B_parse_packet(packet)

                print(f"  [B] Packet #{packet_count} → "
                      f"start={angles[0]:.2f}° "
                      f"end={angles[-1]:.2f}° "
                      f"speed={speed_hz:.1f}Hz")

                # ════════════════════════════════
                # CHECKPOINT C: intensity filter
                # ════════════════════════════════
                filtered_distances = checkpoint_C_intensity_filter(distances, intensities)

                valid_count = sum(1 for d in filtered_distances if d > 0)
                print(f"  [C] Intensity filter → {valid_count}/12 valid points")

                # accumulate this packet's points into current rotation
                all_angles.extend(angles)
                all_distances.extend(filtered_distances)

                current_end_angle = angles[-1]

                # ════════════════════════════════
                # CHECKPOINT D: full rotation?
                # ════════════════════════════════
                is_complete = checkpoint_D_is_full_rotation(
                    last_end_angle,
                    current_end_angle,
                    len(all_distances)
                )

                if is_complete:
                    scan_count += 1
                    print(f"\n{'═'*50}")
                    print(f"  [D] FULL ROTATION #{scan_count} COMPLETE!")
                    print(f"      Total points accumulated : {len(all_distances)}")
                    print(f"      Angle range              : {min(all_angles):.1f}° → {max(all_angles):.1f}°")

                    # ════════════════════════════════
                    # CHECKPOINT E: prepare for DR-SPAAM
                    # ════════════════════════════════
                    scan_array = checkpoint_E_prepare_for_drspaam(
                        all_angles,
                        all_distances,
                        target_size=TARGET_SIZE
                    )

                    valid_slots = np.sum(scan_array > 0)
                    print(f"  [E] Resampled → shape={scan_array.shape} "
                          f"valid_slots={valid_slots}/{TARGET_SIZE}")
                    print(f"      Min distance : {scan_array[scan_array > 0].min():.3f}m")
                    print(f"      Max distance : {scan_array[scan_array > 0].max():.3f}m")
                    print(f"{'═'*50}\n")

                    # ════════════════════════════════
                    # READY FOR DR-SPAAM!
                    # feed scan_array into detector here:
                    # dets_xy, dets_cls, instance_mask = detector(scan_array)
                    # ════════════════════════════════
                    yield scan_array

                    # reset for next rotation
                    all_angles    = []
                    all_distances = []

                last_end_angle = current_end_angle

    except KeyboardInterrupt:
        print(f"\nStopped. Total scans: {scan_count}, packets: {packet_count}")
    finally:
        ser.close()


# ═══════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════

# if __name__ == "__main__":
#     print("LD19 LiDAR Parser")
#     print("=" * 50)
#     print(f"Port     : {SERIAL_PORT}")
#     print(f"Baudrate : {SERIAL_BAUDRATE}")
#     print(f"Target   : {TARGET_SIZE} points per scan for DR-SPAAM")
#     print("=" * 50)

#     # run pipeline and print each completed scan
#     for scan_array in run_pipeline():
#         print(f"\n✅ SCAN READY FOR DR-SPAAM")
#         print(f"   Shape     : {scan_array.shape}")
#         print(f"   Data type : {scan_array.dtype}")
#         print(f"   Sample    : {scan_array[500:510]}")
#         print(f"   → Next: feed into detector(scan_array)\n")

# ── CALLER ───────────────────────────────────────
if __name__ == "__main__":
    import sys
    import os
    import torch
    import math 
    # Add parent directories to path for imports
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'dr_spaam'))
    sys.path.insert(0, os.path.dirname(__file__))

    from dr_spaam.detector import Detector
    from data_parsing import find_packets, parse_packet

    CHECKPOINT_PATH = os.path.join(
    os.path.dirname(__file__),
    '..',
    'self_supervised_person_detection',
    'ckpt_jrdb_ann_dr_spaam_e20.pth'
     )
     
    HAS_CUDA = torch.cuda.is_available()
    # load detector once before the loop
    detector = Detector(
        CHECKPOINT_PATH,
        model="DR-SPAAM",
        gpu=HAS_CUDA,
        panoramic_scan=True
    )
    detector.set_laser_fov(360)
    print("Detector loaded!\n")

    # receive each full scan from pipeline
    for scan_array in run_pipeline():

        # ── feed to DR-SPAAM ──────────────────────
        dets_xy, dets_cls, instance_mask = detector(scan_array)
        
        # ── filter by confidence ──────────────────
        mask       = dets_cls > 0.5
        detections = dets_xy[mask]
        confidences = dets_cls[mask]

        # ── print results ─────────────────────────
        print(f"Persons detected: {len(detections)}")

        ANGLE_OFFSET = 78.0   # degrees — calibrate this by standing in front
        if len(detections) == 0:
            print("  → No person found\n")
        else:
            for i, (det, conf) in enumerate(zip(detections, confidences)):
                dist = np.sqrt(det[0]**2 + det[1]**2)   # distance from sensor
                angle = math.degrees(math.atan2(det[1], det[0]))

                # apply offset correction
                corrected_angle = angle + ANGLE_OFFSET
                
                # normalize to -180° to +180°
                if corrected_angle > 180:
                    corrected_angle -= 360
                if corrected_angle < -180:
                    corrected_angle += 360

                print(f"  Person {i+1}: "
                      f"X={det[0]:.2f}m  "
                      f"Y={det[1]:.2f}m  "
                      f"distance={dist:.2f}m  "
                    #   f"angle={angle:.1f}°  "
                      f"corrected_angle={corrected_angle:.1f}°  "
                      f"confidence={conf:.2f}")
            print()
            print("\n✅ Person detected — stopping!")
            break   # ← stops the for loop → pipeline stops