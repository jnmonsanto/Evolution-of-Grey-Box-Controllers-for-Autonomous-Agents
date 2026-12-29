"""Motion-dependent terms for the populated hospital's adapted Meng reward.

The actor receives no privileged inputs. The reward uses walker state from the
current simulator frame and the identities of valid, nearest LiDAR returns.
All geometry is in metres. Only the forecast extrapolates beyond this frame.
"""

import math

import numpy as np

from .hospital_navigation import CROWD_HEIGHT, CROWD_RADIUS

REWARD_VERSION = "meng-progress-clearance-v2"
LIMIT = 0.30
ZONE = 1.20
GAIN = 3.2
PHYSICS_HZ = 60
ACTION_TICKS = 6
LINEAR_LIMIT = 0.5
ANGULAR_LIMIT = 2.0
HORIZON = np.arange(2 * PHYSICS_HZ + 1, dtype=float) / PHYSICS_HZ
HORIZON.setflags(write=False)
CONFIRM_STEPS = 5
PROGRESS_EPS = 0.001


def radii(feet, z):
    """Horizontal cross-sections of the pedestrian capsules at the scan height."""
    height = z - feet[:, 2]
    dz = np.maximum(0., np.maximum(CROWD_RADIUS - height, height - (CROWD_HEIGHT - CROWD_RADIUS)))
    return np.sqrt(np.maximum(0., CROWD_RADIUS**2 - dz**2))


def current_velocity(positions, targets, speeds):
    """At reset only, use the tangent to the current walking segment."""
    offset = np.asarray(targets) - positions
    length = np.linalg.norm(offset, axis=1)
    return (offset * (np.asarray(speeds) / np.where(length > 0, length, 1.))[:, None])[:, :2]


def snapshot(pose, subgoal, distance, progress, crowd, visible, scan_z, penultimate=None):
    """Copy mutable simulator positions before the next six physics ticks."""
    feet = np.empty((0, 3)) if crowd is None else crowd.positions.copy()
    if not len(feet):
        velocity = np.empty((0, 2))
    elif penultimate is None:
        targets = [path[k] for path, k in zip(crowd.paths, crowd.waypoints, strict=True)]
        velocity = current_velocity(feet, targets, crowd.speeds)
    else:
        velocity = (feet[:, :2] - penultimate[:, :2]) * PHYSICS_HZ
    radius = radii(feet, scan_z)
    return dict(pose=np.array(pose, dtype=float), subgoal=np.array(subgoal, dtype=float),
                distance=float(distance), progress=float(progress), feet=feet, velocity=velocity,
                radius=radius, visible=sorted(visible),
                gaps=np.linalg.norm(feet[:, :2] - pose[:2], axis=1) - radius)


def arc(yaw, command):
    """Integrate a constant unicycle command, including the straight-line limit."""
    speed = LINEAR_LIMIT / 2 * (1 + float(command[0]))
    half = HORIZON * (ANGULAR_LIMIT / 2 * float(command[1]))
    offset = speed * HORIZON * np.sinc(half / np.pi)
    return offset[:, None] * np.column_stack((np.cos(yaw + half), np.sin(yaw + half)))


def progress_fraction(hold, keep, chosen):
    """Fraction of one walker's predicted shortfall recovered beyond both alternatives."""
    if keep > LIMIT or chosen > LIMIT:
        return 1.
    reference = max(hold, keep)
    if reference >= LIMIT or chosen <= reference:
        return 0.
    return min(1., float((chosen - reference) / (LIMIT - reference)))


def forecast(x, yaw, drift, walkers, velocity, radius, ids, command, *, with_scale=False):
    """Compare the command with holding and continuing measured drift for each visible walker.

    The default three outputs keep existing trajectory readers compatible.
    """
    if not ids:
        return ({}, set(), set(), 1.) if with_scale else ({}, set(), set())
    delta = walkers[ids, :2] - x
    future = delta[:, None, :] + HORIZON[None, :, None] * velocity[ids, None, :]

    def minimum(d):
        return np.sqrt(np.min((d * d).sum(axis=2), axis=1)) - radius[ids]

    hold = minimum(future)
    keep = minimum(future - HORIZON[:, None] * drift)
    chosen = minimum(future - arc(yaw, command))
    cost = np.maximum(0., LIMIT - chosen) - np.maximum(0., LIMIT - hold)
    worse = {j: float(c) for j, c in zip(ids, cost) if c > 1.e-10}
    prior = {j for j, k in zip(ids, keep) if k <= LIMIT}
    created = {j for j, k, h, c in zip(ids, keep, hold, chosen)
               if k > LIMIT and h > LIMIT and c <= LIMIT}
    if with_scale:
        scale = min(progress_fraction(h, k, c) for h, k, c in zip(hold, keep, chosen, strict=True))
        return worse, prior, created, scale
    return worse, prior, created


class Crossings:
    """Track previously forecast conflicts through occlusion for one target."""

    def __init__(self):
        self.open = {}
        self.excluded = set()
        self.paid = set()

    def update(self, prior, created, worse, before, after, old_d, new_d, old_arc, new_arc, terminal):
        # Manufacturing a threat also disqualifies a simultaneous manoeuvre.
        if created:
            self.excluded.update(created, self.open, prior)
        self.excluded.update(np.flatnonzero(after <= LIMIT).tolist())
        for j in sorted(prior - self.paid - self.excluded):
            self.open.setdefault(j, (old_d, old_arc, False, 0))

        credit = {}
        for j, (distance, progress, inside, ticks) in list(self.open.items()):
            if terminal or j in self.excluded or before[j] <= LIMIT:
                del self.open[j]
                continue
            inside = inside or before[j] < ZONE or after[j] < ZONE
            if not inside and j not in prior:
                del self.open[j]
                continue
            ticks = ticks + 1 if inside and after[j] > ZONE else 0
            if ticks < CONFIRM_STEPS:
                self.open[j] = (distance, progress, inside, ticks)
                continue
            if worse:
                self.excluded.add(j)
            else:
                forward = distance - new_d > PROGRESS_EPS and new_arc - progress > PROGRESS_EPS
                credit[j] = 1. if forward else .5
                self.paid.add(j)
            del self.open[j]
        return credit


def score(raw, gain, sub_gain, worst, credit, collision, arrival, timeout, *, progress_scale=1.):
    """Apply the adaptation once, preserving the existing ending precedence."""
    out = dict(raw, conflict=0., avoidance=0.)
    if collision:
        out["obstacle"] = -20.
    elif not (arrival or timeout):
        out["heading"] = min(raw["heading"], GAIN * max(0., min(gain, sub_gain)))
        if worst > 0:
            out["goal"] = min(0., out["goal"])
            out["heading"] = min(0., out["heading"])
            out["conflict"] = -GAIN * worst
        else:
            for term in ("goal", "heading"):
                if out[term] > 0:
                    out[term] *= progress_scale
            out["avoidance"] = float(sum(credit.values()))
    return out


class NavigationReward:
    """One instance per target. Inputs are ordered snapshots of a single action."""

    def __init__(self):
        self.crossings = Crossings()
        self.drift = np.zeros(2)

    def evaluate(self, old, new, command, terms, collision, success, timeout):
        p, q = old["pose"], new["pose"]
        position, end = p[:2], q[:2]
        # Hold the pre-action guidance point fixed even if the lookahead advanced.
        sub_gain = math.dist(position, old["subgoal"]) - math.dist(end, old["subgoal"])
        gain = old["distance"] - new["distance"]
        worse, prior, created, scale = forecast(
            position, p[3], self.drift, old["feet"], old["velocity"],
            old["radius"], old["visible"], command, with_scale=True)
        self.drift = (end - position) * (PHYSICS_HZ / ACTION_TICKS)
        terminal = collision or success or timeout
        if terminal:
            scale = 1.
        credit = self.crossings.update(prior, created, worse, old["gaps"], new["gaps"],
                                       old["distance"], new["distance"], old["progress"], new["progress"],
                                       terminal)
        parts = score(terms, gain, sub_gain, max(worse.values(), default=0.), credit,
                      collision, success, timeout, progress_scale=scale)
        details = dict(gain=gain, sub_gain=sub_gain, progress_scale=scale, worse=worse, prior=sorted(prior),
                       created=sorted(created), credit=credit, visible=old["visible"],
                       raw_heading=float(terms["heading"]), progress=new["progress"])
        return parts, details
