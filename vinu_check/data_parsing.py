import numpy as np

HEADER     = 0x54
VERLEN     = 0x2C
PACKET_LEN = 47
NUM_POINTS = 12

def parse_packet(pkt):
    """
    Corrected LD19 packet layout:
    [0]     = 0x54 header
    [1]     = 0x2C verlen
    [2-3]   = speed (little endian)
    [4-5]   = start angle (little endian, unit = 0.01 deg)
    [6..41] = 12 points x 3 bytes each:
                byte0+byte1 = distance in mm (little endian)
                byte2       = intensity
    [42-43] = end angle (little endian, unit = 0.01 deg)
    [44-45] = timestamp
    [46]    = CRC
    """
    if pkt[0] != HEADER or pkt[1] != VERLEN:
        return None, None, None

    start_angle = (pkt[5] << 8 | pkt[4]) / 100.0
    end_angle   = (pkt[43] << 8 | pkt[42]) / 100.0

    # handle 360→0 wraparound
    if end_angle < start_angle:
        end_angle += 360.0

    angles    = np.linspace(start_angle, end_angle, NUM_POINTS)
    distances = []
    intensities = []

    for i in range(NUM_POINTS):
        base     = 6 + i * 3
        dist_mm  = pkt[base + 1] << 8 | pkt[base]   # little endian
        dist_m   = dist_mm / 1000.0
        intensity = pkt[base + 2]
        distances.append(dist_m)
        intensities.append(intensity)

    return angles, np.array(distances), np.array(intensities)


def find_packets(buffer):
    """Extract complete valid packets from raw byte buffer."""
    packets = []
    i = 0
    while i < len(buffer) - PACKET_LEN:
        if buffer[i] == HEADER and buffer[i+1] == VERLEN:
            pkt = buffer[i:i+PACKET_LEN]
            packets.append(bytes(pkt))
            i += PACKET_LEN   # jump to next expected packet
        else:
            i += 1            # slide forward one byte
    return packets
