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

    def test_incomplete_stream_is_rejected(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.audit()

    def test_stale_stamp_is_rejected(self):
        self.rows[-1]["ros"]["stamp_ns"] = self.rows[0]["ros"]["stamp_ns"]
        with self.assertRaisesRegex(ValueError, "timestamp"):
            self.audit()

    def test_reward_projection_cannot_use_policy_target(self):
        self.rows[-1]["reward_goal"] = [.75, 0.]
        with self.assertRaisesRegex(ValueError, "Scoring projection"):
            self.audit()

    def test_contact_and_clearance_count_once(self):
        counts = totals([dict(actions=1, contact=True, clearance_breach=True, outcome="collision")])
        self.assertEqual((counts["attempts"], counts["contact"], counts["clearance"]), (1, 1, 0))


if __name__ == "__main__":
    unittest.main()
