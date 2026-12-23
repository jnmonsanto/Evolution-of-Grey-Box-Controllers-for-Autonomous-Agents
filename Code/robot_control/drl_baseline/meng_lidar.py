"""A1M8-based simulator settings shared by RTX and the fixed-step PhysX runner."""

import math

# One sweep per six physics ticks at the A1M8 rated maximum.
SCAN_HZ = 10
RAYS = 360
NEAR_M = 0.2
FAR_M = 12.0
# Beam count, first sensor bearing and increment (radians), then near and far limits (m).
# Exclude +π because that direction is already represented by −π before mount rotation.
A1_PROFILE = (RAYS, -math.pi, 2 * math.pi / RAYS, NEAR_M, FAR_M)

# Historical profiles exercise different fields of view in geometry tests only.
A2_PROFILE = (800, -math.pi, 2 * math.pi / 800, 0.2, 12.0)
HOKUYO_PROFILE = (1081, math.radians(-135), math.radians(0.25), 0.1, 30.0)
