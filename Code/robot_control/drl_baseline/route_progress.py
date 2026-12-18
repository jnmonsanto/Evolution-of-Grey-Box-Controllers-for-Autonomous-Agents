"""Monotonic arc-length progress along a frozen route and its heading sub-goal.

Meng et al. (2025, §3.1.2) feed "the most recent path points" and compute the
heading reward from "the sub-goal" without specifying how the point is chosen.
The 0.5 m lookahead is the adopted Isaac adaptation. The 2 m search window is
a local implementation choice that limits jumps onto later parts of the path. Only the heading sub-goal uses
them: the Eq. 2 progress term and the 0.3 m success tolerance stay on the final
target.
"""

import numpy as np

from .evaluation_manifest import LOOKAHEAD_M

PROJECTION_WINDOW_M = 2.0


class RouteProgress:
    def __init__(self, route, lookahead=LOOKAHEAD_M, window=PROJECTION_WINDOW_M):
        points = np.asarray(route, dtype=float)[:, :2]
        if len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("A route needs at least two points")
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if not lengths.any():
            raise ValueError("A route needs nonzero planar length")
        self.points = points
        self.lengths = lengths
        self.starts = np.concatenate(([0.0], np.cumsum(lengths)))
        self.total = float(self.starts[-1])
        self.lookahead = lookahead
        self.window = window
        self.progress = 0.0

    def update(self, position):
        """Project onto nearby route segments and never move progress backwards."""
        position = np.asarray(position, dtype=float)[:2]
        best_distance, best_arc = np.inf, self.progress
        for index, length in enumerate(self.lengths):
            if length == 0 or self.starts[index + 1] < self.progress:
                continue
            if self.starts[index] > self.progress + self.window:
                break
            delta = self.points[index + 1] - self.points[index]
            lower = max(0.0, (self.progress - self.starts[index]) / length)
            upper = min(1.0, (self.progress + self.window - self.starts[index]) / length)
            fraction = float(np.clip(
                np.dot(position - self.points[index], delta) / length**2, lower, upper))
            distance = np.linalg.norm(position - (self.points[index] + fraction * delta))
            # Prefer the first arc on a tie so an intersection cannot cause a jump.
            if distance < best_distance - 1e-12:
                best_distance = distance
                best_arc = self.starts[index] + fraction * length
        self.progress = max(self.progress, float(best_arc))
        return self.progress

    def point_at(self, arc):
        arc = float(np.clip(arc, 0.0, self.total))
        index = min(int(np.searchsorted(self.starts, arc, side="right")) - 1, len(self.lengths) - 1)
        length = self.lengths[index]
        fraction = 0.0 if length == 0 else (arc - self.starts[index]) / length
        return self.points[index] + fraction * (self.points[index + 1] - self.points[index])

    @property
    def sub_goal(self):
        return self.point_at(self.progress + self.lookahead)
