"""Robot-local temporal LiDAR raster and sub-goal coordinates."""

import numpy as np

GRID_SIZE = 80
CELL_METERS = 0.125
HISTORY_SECONDS = 0.5
HISTORY_FRAMES = 10


def scan_points(ranges, angle_min, angle_increment, range_min, range_max,
                sensor_pose=(0.0, 0.0, 0.0)):
    """Project valid laser returns into the base frame using planar extrinsics."""
    ranges = np.asarray(ranges, dtype=np.float64)
    valid = np.isfinite(ranges) & (ranges > 0)
    valid &= (ranges >= range_min) & (ranges <= range_max)
    angles = angle_min + np.flatnonzero(valid) * angle_increment + sensor_pose[2]
    distances = ranges[valid]
    return np.column_stack((
        distances * np.cos(angles) + sensor_pose[0],
        distances * np.sin(angles) + sensor_pose[1],
    ))


def temporal_raster(history):
    """Encode up to ten recent (time in seconds, Nx2 base-frame points) scans."""
    grid = np.zeros((1, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    if not history:
        return grid
    newest = history[-1][0]
    recent = [points for stamp, points in history
              if newest - HISTORY_SECONDS - 1e-9 <= stamp <= newest][-HISTORY_FRAMES:]
    first_rank = HISTORY_FRAMES - len(recent) + 1
    for rank, points in enumerate(recent, start=first_rank):
        cells = np.floor(points / CELL_METERS + GRID_SIZE / 2).astype(np.int64)
        inside = np.all((cells >= 0) & (cells < GRID_SIZE), axis=1)
        x, y = cells[inside].T
        grid[0, y, x] = rank / HISTORY_FRAMES
    return grid


def local_goal(pose, goal):
    """Transform a world-frame waypoint into the current planar base frame."""
    dx, dy = np.asarray(goal) - pose[:2]
    cosine, sine = np.cos(pose[2]), np.sin(pose[2])
    return np.array((cosine * dx + sine * dy, -sine * dx + cosine * dy),
                    dtype=np.float32)
