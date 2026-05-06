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
    Phase 1 (0-10 seconds) → learn background (bright green dots)
    Phase 2 (after 10s)    → detect persons with A/B/C IDs
                             each person has unique color trail
                             yellow X marker for all persons
                             boundary box yellow → red on alert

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

# ── person colors — each person gets unique color ─────────
PERSON_COLORS = [
    '#3399FF',   # A → blue
    '#FF3333',   # B → red
    '#FF8C00',   # C → orange
    '#AA33FF',   # D → purple
    '#33FFCC',   # E → cyan
    '#FF33AA',   # F → pink
    '#CCFF33',   # G → lime
    '#FF9933',   # H → amber
]

X_MARKER_COLOR = '#FFD700'   # yellow X for ALL persons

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
# CHECKPOINT A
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
    return packets, bytearray(buffer[i:])


def _validate_crc(packet: bytes) -> bool:
    crc = 0
    for byte in packet[:46]:
        crc = CRC_TABLE[(crc ^ byte) & 0xFF]
    return crc == packet[46]


# ═══════════════════════════════════════════════════════════
# CHECKPOINT B
# ═══════════════════════════════════════════════════════════

def checkpoint_B_parse_packet(packet: bytes):
    speed_hz    = _read_uint16(packet, 2) / 360.0
    start_angle = _read_uint16(packet, 4) / 100.0
    end_angle   = _read_uint16(packet, 42) / 100.0

    if end_angle >= start_angle:
        step = (end_angle - start_angle) / (NUM_POINTS - 1)
    else:
        step = (360.0 + end_angle - start_angle) / (NUM_POINTS - 1)

    angles, distances, intensities = [], [], []
    for i in range(NUM_POINTS):
        base = 6 + i * 3
        angles.append((start_angle + step * i) % 360.0)
        distances.append(_read_uint16(packet, base) / 1000.0)
        intensities.append(packet[base + 2])

    return angles, distances, intensities, speed_hz


def _read_uint16(data: bytes, index: int) -> int:
    return (data[index + 1] << 8) | data[index]


# ═══════════════════════════════════════════════════════════
# CHECKPOINT C
# ═══════════════════════════════════════════════════════════

def checkpoint_C_intensity_filter(distances, intensities):
    return [
        d if (d > 0.0 and INTENSITY_MIN <= intensity <= INTENSITY_MAX) else 0.0
        for d, intensity in zip(distances, intensities)
    ]


# ═══════════════════════════════════════════════════════════
# CHECKPOINT D
# ═══════════════════════════════════════════════════════════

def checkpoint_D_is_full_rotation(last_end, current_end, total_points):
    return (last_end > 300.0 and current_end < 60.0 and total_points > 350)


# ═══════════════════════════════════════════════════════════
# CHECKPOINT E
# ═══════════════════════════════════════════════════════════

def checkpoint_E_prepare_for_drspaam(all_angles, all_distances, target_size=TARGET_SIZE):
    scan_array = np.zeros(target_size, dtype=np.float32)
    if not all_angles:
        return scan_array

    angles    = np.array(all_angles)
    distances = np.array(all_distances)

    # sort by angle
    sort_idx  = np.argsort(angles)
    angles    = angles[sort_idx]
    distances = distances[sort_idx]

    slots = np.clip(
        np.round((angles / 360.0) * (target_size - 1)).astype(int),
        0, target_size - 1
    )
    for slot, dist in zip(slots, distances):
        if dist > 0.0:
            scan_array[slot] = dist

    # ✅ THE FIX: rearrange from [0°→360°] to [-180°→+180°]
    # detector expects: slot 0 = -180°, slot 545 = 0°, slot 1090 = +180°
    # our array has:    slot 0 = 0°,    slot 545 = 180°, slot 1090 = 360°
    # solution: roll array by half → shift 0° to center
    half = target_size // 2
    scan_array = np.roll(scan_array, half)

    return scan_array

# ═══════════════════════════════════════════════════════════
# PIPELINE
# ═══════════════════════════════════════════════════════════

def run_pipeline():
    ser            = serial.Serial(SERIAL_PORT, SERIAL_BAUDRATE, timeout=1)
    buffer         = bytearray()
    all_angles     = []
    all_distances  = []
    last_end_angle = 0.0
    scan_count     = 0

    print(f"Connected to {SERIAL_PORT} at {SERIAL_BAUDRATE} baud")
    print("Waiting for sensor to stabilize...\n")

    try:
        while True:
            raw = ser.read(256)
            if not raw:
                continue
            buffer.extend(raw)
            packets, buffer = checkpoint_A_find_all_packets(buffer)
            for packet in packets:
                angles, distances, intensities, _ = checkpoint_B_parse_packet(packet)
                filtered = checkpoint_C_intensity_filter(distances, intensities)
                all_angles.extend(angles)
                all_distances.extend(filtered)
                current_end = angles[-1]
                if checkpoint_D_is_full_rotation(last_end_angle, current_end, len(all_distances)):
                    scan_count += 1
                    yield checkpoint_E_prepare_for_drspaam(all_angles, all_distances)
                    all_angles    = []
                    all_distances = []
                last_end_angle = current_end
    except KeyboardInterrupt:
        print(f"\nStopped. Scans: {scan_count}")
    finally:
        ser.close()


# ═══════════════════════════════════════════════════════════
# SIMPLE TRACKER
# ═══════════════════════════════════════════════════════════

class SimpleTracker:
    """
    Tracks multiple persons using nearest-distance matching.
    Assigns letter names A, B, C... with unique colors.
    """
    LETTERS = 'ABCDEFGHIJ'

    def __init__(self, max_distance=0.5, max_missing=15):
        self.tracks       = {}
        self.next_id      = 0
        self.max_distance = max_distance
        self.max_missing  = max_missing

    def update(self, detections):
        matched_tracks = set()
        matched_dets   = set()

        # match detections to existing tracks
        for det_i, (dx, dy) in enumerate(detections):
            best_id, best_dist = None, self.max_distance
            for tid, track in self.tracks.items():
                tx, ty = track['pos']
                dist   = np.sqrt((dx-tx)**2 + (dy-ty)**2)
                if dist < best_dist:
                    best_dist, best_id = dist, tid
            if best_id is not None:
                self.tracks[best_id]['pos']     = (dx, dy)
                self.tracks[best_id]['missing'] = 0
                self.tracks[best_id]['trail'].append((dx, dy))
                if len(self.tracks[best_id]['trail']) > TRAIL_LENGTH:
                    self.tracks[best_id]['trail'].pop(0)
                matched_tracks.add(best_id)
                matched_dets.add(det_i)

        # new detections = new persons
        for det_i, (dx, dy) in enumerate(detections):
            if det_i not in matched_dets:
                tid   = self.next_id
                name  = self.LETTERS[tid % len(self.LETTERS)]
                color = PERSON_COLORS[tid % len(PERSON_COLORS)]
                self.next_id += 1
                self.tracks[tid] = {
                    'name': name, 'pos': (dx, dy),
                    'trail': [(dx, dy)], 'missing': 0, 'color': color
                }
                print(f"  → Person {name} ENTERED")

        # increment missing counter
        to_remove = []
        for tid, track in self.tracks.items():
            if tid not in matched_tracks:
                track['missing'] += 1
                if track['missing'] >= self.max_missing:
                    to_remove.append(tid)
                    print(f"  → Person {track['name']} LEFT")
        for tid in to_remove:
            del self.tracks[tid]

        return self.tracks


# ═══════════════════════════════════════════════════════════
# VISUALIZATION HELPERS
# ═══════════════════════════════════════════════════════════

def scan_to_xy(scan_array, target_size=TARGET_SIZE):
    angles_rad = np.deg2rad(np.linspace(0, 360, target_size, endpoint=False))
    valid      = scan_array > 0
    return scan_array[valid] * np.cos(angles_rad[valid]), scan_array[valid] * np.sin(angles_rad[valid])


def is_inside_boundary(x, y):
    return abs(x) <= BOUNDARY_SIZE and abs(y) <= BOUNDARY_SIZE


def setup_plot():
    plt.ion()
    fig, ax = plt.subplots(figsize=(9, 9), facecolor='#0D0D0D')
    ax.set_facecolor('#0D0D0D')
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect('equal')
    ax.grid(True, color='#1A1A1A', linewidth=0.5)
    ax.axhline(0, color='#2A2A2A', linewidth=0.8)
    ax.axvline(0, color='#2A2A2A', linewidth=0.8)
    ax.set_xlabel('X (meters)', color='#666666', fontsize=10)
    ax.set_ylabel('Y (meters)', color='#666666', fontsize=10)
    ax.tick_params(colors='#666666')

    # yellow 5m boundary box
    ax.add_patch(patches.Rectangle(
        (-BOUNDARY_SIZE, -BOUNDARY_SIZE),
        BOUNDARY_SIZE * 2, BOUNDARY_SIZE * 2,
        linewidth=2.0, edgecolor='#FFD700',
        facecolor='none', linestyle='--', zorder=8
    ))

    # distance rings
    for r in range(1, 7):
        ax.add_patch(plt.Circle((0, 0), r, color='#1E1E1E', fill=False, linewidth=0.5))
        ax.text(r + 0.05, 0.1, f'{r}m', color='#3A3A3A', fontsize=7)

    # green sensor triangle
    ax.plot(0, 0, marker='^', color='#00FF88', markersize=14, zorder=10)
    ax.set_title('LD19 LiDAR — Starting...', color='white', fontsize=12, pad=10)
    fig.tight_layout()
    return fig, ax


# ═══════════════════════════════════════════════════════════
# MAIN VISUALIZER
# ═══════════════════════════════════════════════════════════

def run_visualizer():

    HAS_CUDA = torch.cuda.is_available()
    print(f"CUDA: {HAS_CUDA}")
    print("Loading DR-SPAAM...")
    detector = Detector(CHECKPOINT_PATH, model="DR-SPAAM", gpu=HAS_CUDA, panoramic_scan=True)
    detector.set_laser_fov(360)
    print("Detector ready!\n")

    fig, ax  = setup_plot()
    tracker  = SimpleTracker(max_distance=0.5, max_missing=5)

    start_time       = time.time()
    scan_count       = 0
    background_scans = []
    phase            = 1
    scatter_bg       = None
    scatter_scan     = None
    person_plots     = {}

    print(f"Phase 1: Learning background for {BACKGROUND_SECONDS}s")
    print("Keep area CLEAR of people!\n")

    try:
        for scan_array in run_pipeline():
            scan_count     += 1
            elapsed         = time.time() - start_time
            x_scan, y_scan  = scan_to_xy(scan_array)

            # ══════════════════════════════════════════════
            # PHASE 1 — Background learning
            # ══════════════════════════════════════════════
            if elapsed < BACKGROUND_SECONDS:
                background_scans.append(scan_array.copy())
                remaining = BACKGROUND_SECONDS - elapsed

                if scatter_scan is not None:
                    scatter_scan.remove()
                # bright green dots during learning phase
                scatter_scan = ax.scatter(x_scan, y_scan, s=2, c='#004422', zorder=2)

                ax.set_title(
                    f'Phase 1 — Learning Background...  {remaining:.1f}s\n'
                    f'({len(background_scans)} scans)  Keep area CLEAR!',
                    color='#FFD700', fontsize=11
                )
                plt.draw()
                plt.pause(0.001)
                continue

            # ── transition to phase 2 ────────────────────
            if phase == 1:
                phase = 2
                print(f"\n{'═'*50}")
                print(f"Background learned! {len(background_scans)} scans.")

                bg_average = np.mean(np.stack(background_scans, axis=0), axis=0)
                x_bg, y_bg = scan_to_xy(bg_average)

                if scatter_scan is not None:
                    scatter_scan.remove()
                    scatter_scan = None

                # permanent bright green background dots
                scatter_bg = ax.scatter(
                    x_bg, y_bg,
                    s=4, c='#006633',    # dark muted green background
                    zorder=2,
                    label='Background'
                )
                ax.legend(loc='upper right', facecolor='#1A1A1A',
                          edgecolor='#333333', labelcolor='white', fontsize=8)
                print("Detection starting!")
                print(f"{'═'*50}\n")

            # ══════════════════════════════════════════════
            # PHASE 2 — Detection + tracking
            # ══════════════════════════════════════════════
            dets_xy, dets_cls, _ = detector(scan_array)
            mask          = dets_cls > CONFIDENCE_THRESHOLD
            detections    = dets_xy[mask]
            # DEBUG — print raw values
            print(f"  Raw dets_xy: {detections}")
            print(f"  Expected: person at ~3m from sensor")

            det_positions = [(d[0], d[1]) for d in detections]
            active_tracks = tracker.update(det_positions)
            person_inside = any(is_inside_boundary(t['pos'][0], t['pos'][1])
                                for t in active_tracks.values())

            # console output
            print(f"Scan #{scan_count} | Persons: {len(active_tracks)} | "
                  f"Inside: {sum(1 for t in active_tracks.values() if is_inside_boundary(t['pos'][0], t['pos'][1]))} | "
                  f"{elapsed:.0f}s")
            for tid, track in active_tracks.items():
                cx, cy = track['pos']
                dist   = np.sqrt(cx**2 + cy**2)
                angle  = math.degrees(math.atan2(cy, cx)) + ANGLE_OFFSET
                flag   = "⚠️ INSIDE!" if is_inside_boundary(cx, cy) else ""
                print(f"  Person {track['name']}: dist={dist:.2f}m  angle={angle:.1f}°  {flag}")

            # clear all previous person plots
            for plots in person_plots.values():
                if plots.get('sx')     is not None: plots['sx'].remove()
                if plots.get('st')     is not None: plots['st'].remove()
                for obj in plots.get('lines', []): obj.remove()
                for obj in plots.get('texts', []): obj.remove()
            person_plots = {}

            # current scan (very dim)
            if scatter_scan is not None:
                scatter_scan.remove()
            scatter_scan = ax.scatter(x_scan, y_scan, s=1, c='#0A1A0A', zorder=1)

            # draw each active person
            for tid, track in active_tracks.items():
                name   = track['name']
                color  = track['color']
                trail  = track['trail']
                cx, cy = track['pos']
                dist   = np.sqrt(cx**2 + cy**2)
                angle  = math.degrees(math.atan2(cy, cx)) + ANGLE_OFFSET
                inside = is_inside_boundary(cx, cy)
                plots  = {'lines': [], 'texts': [], 'sx': None, 'st': None}

                # trail dots + line (person color)
                if len(trail) > 1:
                    tx = [p[0] for p in trail]
                    ty = [p[1] for p in trail]
                    plots['st'] = ax.scatter(
                        tx, ty,
                        s=np.linspace(4, 35, len(trail)),
                        c=color, alpha=0.4, zorder=5
                    )
                    line, = ax.plot(tx, ty, color=color,
                                    linewidth=1.5, alpha=0.3, zorder=3)
                    plots['lines'].append(line)

                # yellow X marker (same for all persons)
                plots['sx'] = ax.scatter(
                    cx, cy,
                    s=80, c=X_MARKER_COLOR,
                    marker='X', zorder=6, linewidths=2
                )

                # label in person color: name + dist + angle
                t = ax.text(
                    cx + 0.15, cy + 0.15,
                    f"{name}\ndist={dist:.1f}m\nangle={angle:.0f}°",
                    color=color, fontsize=9,
                    fontweight='bold', zorder=7
                )
                plots['texts'].append(t)

                # inside warning
                if inside:
                    w = ax.text(
                        cx + 0.15, cy - 0.4,
                        '⚠️ INSIDE!',
                        color='#FF3333', fontsize=8,
                        fontweight='bold', zorder=7
                    )
                    plots['texts'].append(w)

                person_plots[tid] = plots

            # boundary box color
            for patch in ax.patches:
                if isinstance(patch, patches.Rectangle):
                    patch.set_edgecolor('#FF3333' if person_inside else '#FFD700')
                    patch.set_linewidth(2.5 if person_inside else 2.0)

            # title
            names  = [t['name'] for t in active_tracks.values()]
            status = "🔴 ALERT — PERSON INSIDE!" if person_inside else "🟢 CLEAR"
            ax.set_title(
                f'Phase 2 — {status}\n'
                f'Scan #{scan_count}  |  Persons: {len(active_tracks)} {names}  |  {elapsed:.0f}s',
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