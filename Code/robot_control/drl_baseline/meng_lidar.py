"""A1M8-based simulator settings shared by RTX and the fixed-step PhysX runner."""

import math

# One sweep per six physics ticks at the A1M8 rated maximum.
SCAN_HZ = 10
RAYS = 360
NEAR_M = 0.2
FAR_M = 12.0
A1_PROFILE = (RAYS, -math.pi, 2 * math.pi / RAYS, NEAR_M, FAR_M)

# Historical integration profiles retained for geometry regression tests only.
A2_PROFILE = (800, -math.pi, 2 * math.pi / 800, 0.2, 12.0)
HOKUYO_PROFILE = (1081, math.radians(-135), math.radians(0.25), 0.1, 30.0)
