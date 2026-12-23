"""Scripted validation controller. Uses measured LiDAR returns and odometry only."""
from dataclasses import dataclass
import math

import numpy as np

from .hospital_navigation import CROWD_RADIUS
from .sequential import route_follow_policy

# An optional scripted comparison for estimated odometry only. It receives individual scan points
# and never modifies a PPO prediction or reward.
DT = .1
HORIZON = 3.0
TIMES = np.arange(1, round(HORIZON / DT) + 1) * DT


def centres(points):
    """Fit the known simulated capsule radius to contiguous scan arcs, including partial ones."""
    if len(points) < 4:
        return np.empty((0, 2))
    # Treat the sweep as circular so a pedestrian straddling the first and last ray can form a
    # single cluster.
    breaks = np.flatnonzero(np.sum((points - np.roll(points, 1, axis=0))**2, axis=1) > .14**2)
    if not len(breaks):
        breaks = np.array([len(points)-1])
    arcs = np.split(np.roll(points, -int(breaks[0]), axis=0), breaks[1:] - breaks[0])
    # Adjacent surfaces can hide a range jump. Recover complete sub-arcs
    # inside merged clusters rather than discarding the whole cluster.
    found = []
    for group in arcs:
        pieces = [group]
        if len(group) > 10:
            pieces.extend(group[i:i+10] for i in range(0, len(group)-9, 6))
        for arc in pieces:
            if len(arc) < 4 or arc[0] @ arc[0] > 5.2**2:
                continue
            u = arc[-1] - arc[0]
            width = math.hypot(*u)
            if not .11 <= width <= 2 * CROWD_RADIUS + .001:
                continue
            midpoint = (arc[0] + arc[-1]) * .5
            normal = np.array([-u[1], u[0]]) / width
            # The two endpoints form a chord of a circle. Select the possible centre farther from
            # the base origin and check all intervening points.
            depth = math.sqrt(max(0., CROWD_RADIUS**2 - .25 * width**2))
            centre = midpoint + math.copysign(depth, normal @ midpoint) * normal
            error = np.sum((arc-centre)**2, axis=1) - CROWD_RADIUS**2
            if np.max(abs(error)) < .0008 and all(math.dist(centre, p) > .10 for p in found):
                found.append(centre)
                if arc is group:
                    break
    return np.array(found).reshape(-1, 2)


# Store centres in the odometry frame so the robot's own rotation does not appear as pedestrian
# motion.
@dataclass
class Track:
    centre: np.ndarray
    velocity: np.ndarray
    seen: float
    samples: int = 1

    def predicted(self, stamp):
        return self.centre + (stamp-self.seen) * self.velocity


def associate(tracks, detections, stamp):
    """Match once per detection using predicted positions. Coast through brief occlusion."""
    tracks = [t for t in tracks if stamp - t.seen <= .4 + 1e-8]
    pairs = []
    for i, t in enumerate(tracks):
        dt = stamp - t.seen
        for j, p in enumerate(detections):
            distance = math.dist(p, t.predicted(stamp))
            if distance <= 1.65 * dt + .015 and math.dist(p, t.centre) <= 1.7 * dt + .015:
                pairs.append((distance, i, j))
    used, assigned = set(), set()
    # Accept the smallest prediction errors first. Each previous track and each new observation can
    # be used once.
    for _, i, j in sorted(pairs):
        if i in used or j in assigned:
            continue
        t = tracks[i]
        observed = (detections[j] - t.centre) / (stamp - t.seen)
        # A sudden turn makes the old velocity a poor predictor. Accept
        # the new interval estimate immediately on a large innovation.
        gain = 1. if t.samples == 1 or math.dist(observed, t.velocity) > .45 else .65
        t.velocity = (1 - gain)*t.velocity + gain*observed
        t.centre, t.seen = detections[j], stamp
        t.samples += 1
        used.add(i)
        assigned.add(j)
    tracks.extend(Track(p, np.zeros(2), stamp) for j, p in enumerate(detections) if j not in assigned)
    return tracks


class Avoidance:
    """Compare differential-drive arcs and waiting, issuing only the next 100 ms action."""

    def __init__(self):
        self.tracks = []
        self.last = None
        self.side = 0
        self.choice = 'base'

    def __call__(self, observation, points, pose, stamp):
        # A clock reset or a missing scan invalidates velocities carried from a different sequence.
        if self.last is None or stamp <= self.last or stamp - self.last > DT + 1e-6:
            self.tracks.clear()
            self.side = 0
        self.last = stamp
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rot = np.array([[c, s], [-s, c]])
        self.tracks = associate(self.tracks, centres(points) @ rot + pose[:2], stamp)
        moving = [t for t in self.tracks if t.samples >= 2 and np.dot(t.velocity, t.velocity) > .18**2]
        base = route_follow_policy(observation)
        self.choice = 'base'
        if not moving:
            self.side = 0
            return base
        # Forecast relative to the robot's current axes. Each candidate path uses these same axes
        # for all 30 future samples.
        local = (np.array([t.predicted(stamp) for t in moving]) - pose[:2]) @ rot.T
        velocity = np.array([t.velocity for t in moving]) @ rot.T
        future = local + TIMES[:, None, None] * velocity
        heading = math.atan2(observation['goal'][1], observation['goal'][0])
        # Include the time to turn towards the route even if currently stopped.
        nominal = np.maximum(0., TIMES - max(0., abs(heading)-.30)/2) * .4
        nominal = nominal[:, None] * np.array([math.cos(heading), math.sin(heading)])
        # A lateral walker can turn down our route before crossing it. Keep
        # room to turn until the crossing is resolved instead of accelerating
        # through a narrow miss. Never brake for a person approaching from
        # behind or when the slow trajectory itself is threatened.
        conflict = np.min(np.sum((future - nominal[:, None])**2, axis=2))
        standing = np.min(np.sum(future**2, axis=2))
        if min(conflict, standing) > .94**2:
            self.side = 0
            if base[0] > -1 and conflict < 1.45**2:
                crossing = ((local[:, 0] > 0) & (local[:, 0] < 2.3)
                            & (np.abs(velocity[:, 1]) > .45)
                            & (np.abs(velocity[:, 0]) < .4)
                            & (local[:, 1] * velocity[:, 1] < 0)
                            & (np.abs(local[:, 1]) < 1.2 * np.abs(velocity[:, 1])))
                if np.any(crossing):
                    slow = nominal * .25
                    if np.min(np.sum((future - slow[:, None])**2, axis=2)) > .94**2:
                        self.choice = 'slow'
                        return [-.6, base[1]]
            return base

        angles = np.r_[heading, 0., np.arange(-2.8, 2.81, .2)]
        targets = np.tile(angles, 3)
        speeds = np.repeat([.5, .5, .19], len(angles))
        # Two motion families: continuous differential-drive turns, or turn first.
        yaw = np.clip(targets[:, None], -2*(TIMES-.05), 2*(TIMES-.05))
        speed = speeds[:, None] * np.ones_like(yaw)
        turn = slice(len(angles), 2*len(angles))
        speed[turn] *= abs(targets[turn, None] - yaw[turn]) < .40
        paths = np.cumsum(speed[:, :, None] * DT * np.stack((np.cos(yaw), np.sin(yaw)), axis=2), axis=1)
        paths = np.concatenate((paths, np.zeros((1, len(TIMES), 2))))
        # Broadcast over candidate, time, pedestrian and XY axes. Each candidate is judged by its
        # closest approach.
        delta = paths[:, :, None, :] - future[None, :, :, :]
        gaps = np.sqrt(np.min(np.einsum('ijkl,ijkl->ijk', delta, delta), axis=(1, 2)))

        # Present returns that belong to a moving track are already in the forecast.
        fixed = points[np.sum(points**2, axis=1) < 2.0**2]
        if len(fixed):
            fixed = fixed[np.min(np.sum((fixed[:, None] - local)**2, axis=2), axis=1) > .27**2]
        static = np.full(len(paths), 2.)
        if len(fixed):
            disp = paths[:, 1::2, None, :] - fixed
            static = np.sqrt(np.min(np.einsum('ijkl,ijkl->ijk', disp, disp), axis=(1, 2)))
        toward = paths[:, -1] @ np.array([math.cos(heading), math.sin(heading)])
        switching = np.r_[(np.sign(targets) * self.side < 0), False]
        # Reward route progress and separation while discouraging frequent side switches. These
        # hand-tuned preferences are independent of the four PPO reward terms.
        score = (np.minimum(gaps, .96) + .08 * toward - .045 * switching
                 - 6. * np.maximum(.74-gaps, 0.) - 7. * np.maximum(.42-static, 0.))
        # Prefer yielding to a crossing when the stationary footprint is clear.
        if gaps[-1] > .83 and np.min(np.sum((future - nominal[:, None])**2, axis=2)) < .72**2:
            score[-1] += .18
        # Never elect to drive through a measured fixed obstruction.
        score[:-1][static[:-1] < .35] = -np.inf
        index = int(np.argmax(score))
        if index == len(targets):
            self.choice = 'wait'
            return [-1., 0.]
        angle = targets[index]
        self.side = np.sign(angle)
        self.choice = 'left' if angle > .05 else 'right' if angle < -.05 else 'forward'
        # Invert the environment's speed scaling. Only the first command is executed before
        # reconsidering the next scan.
        return [float(4*speed[index, 0] - 1), float(np.clip(angle*4., -1, 1))]
