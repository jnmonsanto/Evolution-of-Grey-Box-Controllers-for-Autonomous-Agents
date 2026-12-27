"""Preserve the heading, turning and contact costs of the archived direct-pose experiment."""

import math

import numpy as np

from drl_baseline.isaac_episode import IsaacEpisode, reward_outcome


def archived_heading_reward(relative_goal, beam_points):
    """Reproduce the original six-beam minima, fixed grid and unsigned separation test."""
    # Meng Eqs. 5–9. Score the sub-goal after motion. The forward half-plane constrains the reward
    # search even though the policy sees a full turn of LiDAR.
    target = float(np.clip(math.atan2(relative_goal[1], relative_goal[0]), -np.pi / 2, np.pi / 2))
    distances = np.linalg.norm(beam_points, axis=1)
    angles = np.arctan2(beam_points[:, 1], beam_points[:, 0])
    # These are ranges from the base centre after applying the mount offset. NaN slots fail the
    # eligibility checks.
    eligible = (distances > 0) & (distances < 5) & (abs(angles) <= np.pi / 2)
    # Keep invalid beam slots so missing returns do not shift group boundaries.
    masked = np.where(eligible, distances, np.inf)
    # Pad the final incomplete group with infinity so it cannot win a minimum.
    groups = np.pad(masked, (0, -len(masked) % 6), constant_values=np.inf).reshape(-1, 6)
    populated = np.flatnonzero(np.isfinite(groups).any(axis=1))
    # Convert each winning within-group index back to the full sweep before looking up its bearing.
    obstacles = angles[6 * populated + np.argmin(groups[populated], axis=1)]
    # An empty forward view gives zero deviation. A completely blocked search uses +π/2 instead.
    chosen = target
    if obstacles.size:
        # Use Eq. 8's half-open grid, then Eq. 9's absolute angular gap. All angles here are in
        # [−π/2, π/2].
        candidates = np.linspace(-np.pi / 2, np.pi / 2, 60, endpoint=False)
        feasible = candidates[np.all(abs(candidates[:, None] - obstacles) >= 0.2, axis=1)]
        # argmin keeps the first computed minimum. An exact tie favours the smaller candidate angle.
        chosen = float(feasible[np.argmin(abs(feasible - target))]) if feasible.size else np.pi / 2
    return 0.6 * (np.pi / 6 - abs(chosen - target))


class ArchivedEpisode(IsaacEpisode):
    _adapt_navigation_reward = False
    _check_floor_seams = False
    _reset_scans = 1  # Reproduce the recorded single sweep at t=0, then fill on actions 1–4.
    _heading_reward = staticmethod(archived_heading_reward)

    @staticmethod
    def _reward_outcome(previous, distance, clearance, yaw_rate, contact, timeout, heading):
        # The saved run tested yaw magnitude in both directions. Preserve the signed
        # command sent to the wheels and use its magnitude only when scoring the step.
        parts, collision, success, deadline = reward_outcome(
            previous, distance, clearance, abs(yaw_rate), contact, timeout, heading)
        # The archived controller also assigned the full cost for a physical contact
        # that the horizontal scan missed.
        if contact:
            parts["obstacle"] = -20.0
        return parts, collision, success, deadline
