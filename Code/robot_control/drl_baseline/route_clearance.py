"""Static hospital route screening, independent of the robot and moving people."""
import math

import numpy as np


# A conservative horizontal envelope that also reserves the 30 cm stop distance.
# The two crossed boxes cover a disc of this radius at every centre on a segment.
ROUTE_RADIUS = .32
MAX_SEGMENT = .08


def segments(route):
    """Split for a tighter conservative bound without moving original corners."""
    path = np.asarray(route, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Expected finite 3-D waypoints")
    result = [path[0]]
    for a, b in zip(path, path[1:]):
        n = math.ceil(math.dist(a, b) / MAX_SEGMENT)
        result.extend(a + (b - a) * (i / n) for i in range(1, n))
        result.append(b)
    return np.array(result)


def blocked(a, b, overlap, radius=ROUTE_RADIUS):
    """Check the swept volume from 1.5 cm to 44.5 cm above the route surface."""
    mid = (a + b) / 2
    mid[2] += .23
    delta = abs(b - a) / 2
    # Every point inside the disc has at least one coordinate within radius/√2. The two boxes cover
    # those cases, enlarged by half the segment displacement on each axis.
    thin = radius / math.sqrt(2)
    return (overlap(mid, delta + [radius, thin, .215]) or
            overlap(mid, delta + [thin, radius, .215]))


# Frozen tours get this read-only check. Only the sampler may call repair before sealing a tour.
def clear(route, overlap):
    path = segments(route)
    return not any(blocked(a, b, overlap) for a, b in zip(path, path[1:]))


def repair(route, overlap):
    """Shift a local neighbourhood smoothly, keeping both endpoints fixed.

    Screen against static collision geometry only. Return None if attempts fail,
    so sampling can retry and frozen inputs can fail explicitly.
    """
    path = segments(route)
    for attempt in range(5):
        bad = [i for i, (a, b) in enumerate(zip(path, path[1:])) if blocked(a, b, overlap)]
        if not bad:
            return np.array(route, dtype=float) if attempt == 0 else path
        if attempt == 4:
            break
        dist = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        # Group nearby obstructions into one detour and recompute the full path after each repair.
        lo = bad[0]
        hi = max(i for i in bad if dist[i] - dist[lo] < 1.) + 1
        ramp = np.maximum(dist[lo] - dist, dist - dist[hi])
        t = np.clip(1 - ramp / 1.35, 0., 1.)
        t = np.minimum(t, np.minimum(dist, dist[-1] - dist) / .7)
        # A smoothstep tapers the offset to zero at both ends. Endpoint positions remain eligible
        # for the same holdout check.
        weight = (t*t*(3 - 2*t))[:, None]
        if not weight.any():
            break
        start = max(0, np.flatnonzero(t)[0]-1)
        end = min(len(path)-1, np.flatnonzero(t)[-1]+1)
        # Try both normals and nearby directions, checking the transition too.
        dx, dy = path[hi,:2] - path[lo,:2]
        normal = math.atan2(dy, dx) + math.pi/2
        # Test near the obstruction first so blocked proposals usually fail after only a few
        # queries.
        order = sorted(range(start, end), key=lambda i: abs(i - (lo+hi-1)/2))
        def detour():
            # Try generous clearance before the required 32 cm envelope. Every accepted option still
            # needs the full path check on the next pass.
            for margin in (.46, ROUTE_RADIUS):
                for size in (.15, .25, .35, .45, .55, .65):
                    for angle in (0, 180, 30, -30, 150, 210, 60, -60, 120, 240, 90, -90):
                        theta = normal + math.radians(angle)
                        option = path + weight * size * np.array([math.cos(theta), math.sin(theta), 0.])
                        if not any(blocked(option[i], option[i+1], overlap,
                                           margin if lo <= i < hi else ROUTE_RADIUS) for i in order):
                            return option
            return None
        path = detour()
        if path is None:
            break
    return None
