"""
LD19 LiDAR — Complete Pipeline
================================
Checkpoints:
    A → Find ALL valid packets in raw byte stream
    B → Parse bytes → distances + angles + intensities
    C → Filter bad points using intensity
    D → Accumulate packets until full 360° rotation
    E → Resample to fixed size → ready for DR-SPAAM

Visualization:
    Phase 1 (0-10 seconds) → learn background
    Phase 2 (after 10s)    → detect persons + show trail

Author: SOMIC CPS Department
"""

import sys
import os
import math
import time
import serial
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

# ── path setup ────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'dr_spaam'))
sys.path.insert(0, os.path.dirname(__file__))

from dr_spaam.detector import Detector

# ═══════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════
SERIAL_PORT          = 'COM3'
SERIAL_BAUDRATE      = 230400

HEADER               = 0x54
VERLEN               = 0x2C
PACKET_LEN           = 47
NUM_POINTS           = 12

INTENSITY_MIN        = 15
INTENSITY_MAX        = 250
TARGET_SIZE          = 1091

CONFIDENCE_THRESHOLD = 0.7
BOUNDARY_SIZE        = 5.0
BACKGROUND_SECONDS   = 10
ANGLE_OFFSET         = 0.0
TRAIL_LENGTH         = 20

CHECKPOINT_PATH      = os.path.join(
    os.path.dirname(__file__),
    '..',
    'self_supervised_person_detection',
    'ckpt_jrdb_ann_dr_spaam_e20.pth'
)

# ── CRC lookup table ──────────────────────────────────────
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
    packets = []
    i = 0
    while i <= len(buffer) - PACKET_LEN:
        if buffer[i] != HEADER:
            i += 1
            continue
        if buffer[i + 1] != VERLEN:
            i += 1
            continue
        if i + PACKET_LEN > len(buffer):
            break
        candidate = bytes(buffer[i:i + PACKET_LEN])
        if not _validate_crc(candidate):
            i += 1
            continue
        packets.append(candidate)
        i += PACKET_LEN
    remaining = bytearray(buffer[i:])
    return packets, remaining


def _validate_crc(packet: bytes) -> bool:
    crc = 0
    for byte in packet[:46]:
        crc = CRC_TABLE[(crc ^ byte) & 0xFF]
    return crc == packet[46]


# ═══════════════════════════════════════════════════════════
# CHECKPOINT B — Parse bytes → distances, angles, intensities
# ═══════════════════════════════════════════════════════════

def checkpoint_B_parse_packet(packet: bytes):
    speed_deg_per_sec = _read_uint16(packet, 2)
    speed_hz          = speed_deg_per_sec / 360.0
    start_angle       = _read_uint16(packet, 4) / 100.0
    end_angle         = _read_uint16(packet, 42) / 100.0

    # wraparound fix
    if end_angle >= start_angle:
        step = (end_angle - start_angle) / (NUM_POINTS - 1)
    else:
        step = (360.0 + end_angle - start_angle) / (NUM_POINTS - 1)

    angles, distances, intensities = [], [], []
    for i in range(NUM_POINTS):
        base      = 6 + i * 3
        dist_mm   = _read_uint16(packet, base)
        dist_m    = dist_mm / 1000.0
        intensity = packet[base + 2]
        angle     = (start_angle + step * i) % 360.0
        angles.append(angle)
        distances.append(dist_m)
        intensities.append(intensity)

    return angles, distances, intensities, speed_hz


def _read_uint16(data: bytes, index: int) -> int:
    return (data[index + 1] << 8) | data[index]


# ═══════════════════════════════════════════════════════════
# CHECKPOINT C — Filter bad points using intensity
# ═══════════════════════════════════════════════════════════

def checkpoint_C_intensity_filter(distances: list, intensities: list) -> list:
    filtered = []
    for dist, intensity in zip(distances, intensities):
        if dist == 0.0 or intensity < INTENSITY_MIN or intensity > INTENSITY_MAX:
            filtered.append(0.0)
        else:
            filtered.append(dist)
    return filtered


# ═══════════════════════════════════════════════════════════
# CHECKPOINT D — Detect full 360° rotation
# ═══════════════════════════════════════════════════════════

def checkpoint_D_is_full_rotation(last_end_angle: float,
                                   current_end_angle: float,
                                   total_points: int) -> bool:
    wraparound_detected = (last_end_angle > 300.0 and current_end_angle < 60.0)
    enough_points       = (total_points > 350)
    return wraparound_detected and enough_points


# ═══════════════════════════════════════════════════════════
# CHECKPOINT E — Resample to fixed size for DR-SPAAM
# ═══════════════════════════════════════════════════════════

def checkpoint_E_prepare_for_drspaam(all_angles: list,
                                      all_distances: list,
                                      target_size: int = TARGET_SIZE) -> np.ndarray:
    scan_array   = np.zeros(target_size, dtype=np.float32)
    if len(all_angles) == 0:
        return scan_array
    angles       = np.array(all_angles)
    distances    = np.array(all_distances)
    slot_indices = np.round((angles / 360.0) * (target_size - 1)).astype(int)
    slot_indices = np.clip(slot_indices, 0, target_size - 1)
    for slot, dist in zip(slot_indices, distances):
        if dist > 0.0:
            scan_array[slot] = dist
    return scan_array


# ═══════════════════════════════════════════════════════════
# PIPELINE — Generator yielding one scan per rotation
# ═══════════════════════════════════════════════════════════

def run_pipeline():
    ser            = serial.Serial(SERIAL_PORT, SERIAL_BAUDRATE, timeout=1)
    buffer         = bytearray()
    all_angles     = []
    all_distances  = []
    last_end_angle = 0.0
    scan_count     = 0
    packet_count   = 0

    print(f"Connected to {SERIAL_PORT} at {SERIAL_BAUDRATE} baud")
    print("Waiting for sensor to stabilize...\n")

    try:
        while True:
            raw = ser.read(256)
            if not raw:
                continue
            buffer.extend(raw)

            packets, buffer = checkpoint_A_find_all_packets(buffer)
            if len(packets) == 0:
                continue

            for packet in packets:
                packet_count += 1
                angles, distances, intensities, speed_hz = checkpoint_B_parse_packet(packet)
                filtered_distances = checkpoint_C_intensity_filter(distances, intensities)
                all_angles.extend(angles)
                all_distances.extend(filtered_distances)
                current_end_angle = angles[-1]

                if checkpoint_D_is_full_rotation(last_end_angle, current_end_angle, len(all_distances)):
                    scan_count += 1
                    scan_array = checkpoint_E_prepare_for_drspaam(all_angles, all_distances)
                    yield scan_array
                    all_angles    = []
                    all_distances = []

                last_end_angle = current_end_angle

    except KeyboardInterrupt:
        print(f"\nStopped. Scans: {scan_count}, Packets: {packet_count}")
    finally:
        ser.close()


# ═══════════════════════════════════════════════════════════
# VISUALIZATION HELPERS
# ═══════════════════════════════════════════════════════════

def scan_to_xy(scan_array, target_size=TARGET_SIZE):
    """Convert distance array to X,Y cartesian points for plotting."""
    angles_deg = np.linspace(0, 360, target_size, endpoint=False)
    angles_rad = np.deg2rad(angles_deg)
    valid      = scan_array > 0
    x          = scan_array[valid] * np.cos(angles_rad[valid])
    y          = scan_array[valid] * np.sin(angles_rad[valid])
    return x, y


def is_inside_boundary(x, y, size=BOUNDARY_SIZE):
    """Returns True if X,Y is inside the ±size boundary box."""
    return abs(x) <= size and abs(y) <= size


def setup_plot():
    """Initialize matplotlib dark-theme visualization window."""
    plt.ion()
    fig, ax = plt.subplots(figsize=(9, 9), facecolor='#0D0D0D')
    ax.set_facecolor('#0D0D0D')
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect('equal')
    ax.grid(True, color='#1E1E1E', linewidth=0.5)
    ax.axhline(0, color='#2E2E2E', linewidth=0.8)
    ax.axvline(0, color='#2E2E2E', linewidth=0.8)
    ax.set_xlabel('X (meters)', color='#888888', fontsize=10)
    ax.set_ylabel('Y (meters)', color='#888888', fontsize=10)
    ax.tick_params(colors='#888888')

    # 5m boundary box
    boundary = patches.Rectangle(
        (-BOUNDARY_SIZE, -BOUNDARY_SIZE),
        BOUNDARY_SIZE * 2, BOUNDARY_SIZE * 2,
        linewidth=1.5, edgecolor='#FFD700',
        facecolor='none', linestyle='--',
        label=f'{BOUNDARY_SIZE}m boundary'
    )
    ax.add_patch(boundary)

    # distance rings
    for r in range(1, 7):
        circle = plt.Circle((0, 0), r, color='#1E1E1E', fill=False, linewidth=0.5)
        ax.add_patch(circle)
        ax.text(r + 0.05, 0.1, f'{r}m', color='#444444', fontsize=7)

    # sensor marker
    ax.plot(0, 0, marker='^', color='#00FF88', markersize=12,
            label='LD19 Sensor', zorder=10)

    ax.set_title('LD19 LiDAR — Starting...', color='white', fontsize=12, pad=10)
    fig.tight_layout()
    return fig, ax


# ═══════════════════════════════════════════════════════════
# MAIN — Visualizer + Detection
# ═══════════════════════════════════════════════════════════

def run_visualizer():

    # ── load detector ──────────────────────────────────────
    HAS_CUDA = torch.cuda.is_available()
    print(f"CUDA: {HAS_CUDA}")
    print("Loading DR-SPAAM...")
    detector = Detector(CHECKPOINT_PATH, model="DR-SPAAM",
                        gpu=HAS_CUDA, panoramic_scan=True)
    detector.set_laser_fov(360)
    print("Detector ready!\n")

    # ── setup plot ─────────────────────────────────────────
    fig, ax = setup_plot()

    # ── state ──────────────────────────────────────────────
    start_time       = time.time()
    scan_count       = 0
    background_scans = []
    phase            = 1
    scatter_bg       = None
    scatter_scan     = None
    scatter_dets     = None
    scatter_trail    = None
    trail_line       = None
    det_texts        = []
    trail_points     = []   # stores last N person positions

    print(f"Phase 1: Learning background for {BACKGROUND_SECONDS}s")
    print("Keep area CLEAR during this phase!\n")

    try:
        for scan_array in run_pipeline():
            scan_count += 1
            elapsed     = time.time() - start_time
            x_scan, y_scan = scan_to_xy(scan_array)

            # ══════════════════════════════════════════════
            # PHASE 1 — Background learning
            # ══════════════════════════════════════════════
            if elapsed < BACKGROUND_SECONDS:
                background_scans.append(scan_array.copy())
                remaining = BACKGROUND_SECONDS - elapsed

                ax.set_title(
                    f'Phase 1 — Learning Background...  {remaining:.1f}s  '
                    f'({len(background_scans)} scans)',
                    color='#FFD700', fontsize=11
                )
                if scatter_scan is not None:
                    scatter_scan.remove()
                scatter_scan = ax.scatter(x_scan, y_scan, s=2, c='#444444')
                plt.draw()
                plt.pause(0.001)
                continue

            # ── transition to phase 2 ────────────────────
            if phase == 1:
                phase = 2
                print(f"\n{'═'*50}")
                print(f"Phase 1 done! {len(background_scans)} scans collected.")

                bg_stack   = np.stack(background_scans, axis=0)
                bg_average = np.mean(bg_stack, axis=0)
                x_bg, y_bg = scan_to_xy(bg_average)

                if scatter_scan is not None:
                    scatter_scan.remove()
                    scatter_scan = None

                scatter_bg = ax.scatter(x_bg, y_bg, s=3, c='#2A2A2A',
                                        label='Background')
                ax.legend(loc='upper right', facecolor='#1A1A1A',
                          edgecolor='#333333', labelcolor='white', fontsize=8)
                print("Background ready! Detection starting...")
                print(f"{'═'*50}\n")

            # ══════════════════════════════════════════════
            # PHASE 2 — Person detection
            # ══════════════════════════════════════════════
            dets_xy, dets_cls, instance_mask = detector(scan_array)

            mask        = dets_cls > CONFIDENCE_THRESHOLD
            detections  = dets_xy[mask]
            confidences = dets_cls[mask]

            inside        = [is_inside_boundary(d[0], d[1]) for d in detections]
            person_inside = any(inside)

            # ── console output ────────────────────────────
            print(f"Scan #{scan_count} | Persons: {len(detections)} | "
                  f"Inside: {sum(inside)} | {elapsed:.0f}s")
            for i, (det, conf) in enumerate(zip(detections, confidences)):
                dist  = np.sqrt(det[0]**2 + det[1]**2)
                angle = math.degrees(math.atan2(det[1], det[0])) + ANGLE_OFFSET
                flag  = "⚠️ INSIDE!" if inside[i] else ""
                print(f"  P{i+1}: {dist:.2f}m  {angle:.1f}°  {conf:.2f}  {flag}")

            # ── clear previous frame plots ────────────────
            if scatter_scan  is not None: scatter_scan.remove()
            if scatter_dets  is not None: scatter_dets.remove()
            if scatter_trail is not None: scatter_trail.remove()
            if trail_line    is not None:
                for line in trail_line:
                    line.remove()
            for t in det_texts:
                t.remove()
            det_texts.clear()
            scatter_trail = None
            trail_line    = None

            # ── draw current scan (dim blue) ──────────────
            scatter_scan = ax.scatter(x_scan, y_scan, s=2, c='#1A3A5C', zorder=2)

            # ── update trail ──────────────────────────────
            if len(detections) > 0:
                # track person 1 (highest confidence)
                best     = np.argmax(confidences)
                trail_points.append((detections[best][0], detections[best][1]))
                if len(trail_points) > TRAIL_LENGTH:
                    trail_points.pop(0)

                if len(trail_points) > 1:
                    trail_x    = [p[0] for p in trail_points]
                    trail_y    = [p[1] for p in trail_points]
                    trail_size = np.linspace(5, 60, len(trail_points))

                    scatter_trail = ax.scatter(
                        trail_x, trail_y,
                        s=trail_size, c='#FF8C00',
                        alpha=0.5, zorder=4
                    )
                    trail_line = ax.plot(
                        trail_x, trail_y,
                        color='#FF8C00', linewidth=1,
                        alpha=0.3, zorder=3
                    )
            else:
                # no person → clear trail
                trail_points = []

            # ── draw detections ───────────────────────────
            if len(detections) > 0:
                det_color    = '#FF3333' if person_inside else '#FF8C00'
                scatter_dets = ax.scatter(
                    detections[:, 0], detections[:, 1],
                    s=200, c=det_color, marker='X', zorder=5
                )
                for i, (det, conf) in enumerate(zip(detections, confidences)):
                    dist  = np.sqrt(det[0]**2 + det[1]**2)
                    angle = math.degrees(math.atan2(det[1], det[0])) + ANGLE_OFFSET
                    t = ax.text(
                        det[0] + 0.15, det[1] + 0.15,
                        f"P{i+1}\n{dist:.1f}m\n{angle:.0f}°\n{conf:.2f}",
                        color=det_color, fontsize=8,
                        fontweight='bold', zorder=6
                    )
                    det_texts.append(t)
            else:
                scatter_dets = None

            # ── boundary box color ────────────────────────
            for patch in ax.patches:
                if isinstance(patch, patches.Rectangle):
                    patch.set_edgecolor('#FF3333' if person_inside else '#FFD700')

            # ── title ─────────────────────────────────────
            status = "🔴 ALERT — PERSON INSIDE!" if person_inside else "🟢 CLEAR"
            ax.set_title(
                f'Phase 2 — {status}\n'
                f'Scan #{scan_count}  |  '
                f'Persons: {len(detections)}  |  '
                f'{elapsed:.0f}s elapsed',
                color='#FF3333' if person_inside else '#00FF88',
                fontsize=10
            )

            plt.draw()
            plt.pause(0.001)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        plt.ioff()
        plt.show()


# ═══════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_visualizer()