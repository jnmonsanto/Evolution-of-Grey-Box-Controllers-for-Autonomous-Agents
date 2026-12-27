"""Small offline checks for the reader. These fixtures never qualify a formal run."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from compare import audit_trace, totals


class TraceTests(unittest.TestCase):
    def setUp(self):
        # The two measurements deliberately disagree by a quarter metre. The
        # stationary robot earns no progress and both routes look straight ahead.
        self.route = [[0., 0.], [2., 0.]]
        reset = dict(kind="reset", action=0, destination=[2., 0.], truth=[0., 0., 0., 0.],
                     guidance=[.25, 0., 0.], sub_goal=[.75, 0.], reward_goal=[.5, 0.],
                     goal_input=[float(np.float32(.1)), 0.],
                     ros=dict(tick=32, stamp_ns=533333333, sample=1, local_xyyaw=[.25, 0., 0.]))
        step = dict(reset, kind="step", action=1, before_m=2., clearance_m=1.5, contact=False,
                    collision=False, timeout=False, success=False, reward=.25,
                    components=dict(goal=0., heading=.25, obstacle=0., rotation=0.),
                    ros=dict(reset["ros"], tick=38, stamp_ns=633333333, sample=2))
        self.rows = [reset, step]
        self.summary = dict(actions=1, starts=1, endings=[], origin=[0., 0., 0.],
                            pose_source="ros-odom", max_position_m=.25, max_yaw_rad=0.,
                            last_message=deepcopy(step["ros"]))

    def audit(self):
        # Use a temporary log, never a run directory or the thesis archive.
        with TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "trace.jsonl").write_text("".join(json.dumps(r)+"\n" for r in self.rows))
            return audit_trace(folder, self.summary, [self.route])

    def test_partial_episode_preserves_both_samples(self):
        segments, stats = self.audit()
        self.assertEqual(len(segments[0]), 1)
        self.assertEqual(stats["ros_samples"], 2)

    def test_exact_goal_radius_keeps_the_episode_open(self):
        # Truth is exactly 30 cm from the destination. Odometry is only 5 cm away.
        self.route[-1] = [.3, 0.]
        for row in self.rows:
            row.update(destination=self.route[-1], sub_goal=self.route[-1],
                       reward_goal=self.route[-1], goal_input=[float(np.float32(.01)), 0.])
        self.rows[-1]["before_m"] = .3
        self.audit()
        self.rows[-1]["success"] = True
        with self.assertRaisesRegex(ValueError, "Ending"):
            self.audit()

    def test_incomplete_stream_is_rejected(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.audit()

    def test_conflict_suppresses_positive_progress_and_heading(self):
        row = self.rows[-1]
        row.update(truth=[.02, 0., 0., 0.], reward_goal=[.52, 0.], reward=-.32,
                   reward_decision=dict(gain=.02, sub_gain=.02, raw_heading=.25,
                                        worse={"3": .1}, credit={}))
        row["components"].update(conflict=-3.2 * .1, avoidance=0., heading=0.)
        self.audit()
        row["components"]["goal"] = .064
        row["reward"] += .064
        with self.assertRaisesRegex(ValueError, "Progress"):
            self.audit()

    def test_stale_stamp_is_rejected(self):
        self.rows[-1]["ros"]["stamp_ns"] = self.rows[0]["ros"]["stamp_ns"]
        with self.assertRaisesRegex(ValueError, "timestamp"):
            self.audit()

    def test_reward_projection_cannot_use_policy_target(self):
        self.rows[-1]["reward_goal"] = [.75, 0.]
        with self.assertRaisesRegex(ValueError, "Scoring projection"):
            self.audit()

    def test_new_deadline_at_action_1200(self):
        # A stopped robot stays in place after action 600 under the new protocol.
        first = self.rows[1]
        for action in range(2, 1201):
            tick = 32 + 6 * action
            msg = dict(first["ros"], sample=action + 1, tick=tick, stamp_ns=round(tick * 1e9 / 60))
            self.rows.append(dict(first, action=action, ros=msg))
        self.rows[-1].update(timeout=True, components=dict(goal=-20., heading=.25), reward=-19.75)
        self.summary.update(actions=1200, target_deadline_actions=1200, endings=[1200],
                            last_message=self.rows[-1]["ros"])
        self.audit()
        self.rows[600]["timeout"] = True
        with self.assertRaisesRegex(ValueError, "Ending"):
            self.audit()

    def test_contact_and_clearance_count_once(self):
        counts = totals([dict(actions=1, contact=True, clearance_breach=True, outcome="collision")])
        self.assertEqual((counts["attempts"], counts["contact"], counts["clearance"]), (1, 1, 0))


if __name__ == "__main__":
    unittest.main()
