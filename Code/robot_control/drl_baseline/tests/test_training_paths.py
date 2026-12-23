"""Use the real continuous crowd integrator and a tiny non-Isaac robot."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from drl_baseline.hospital_navigation import Pedestrians
from drl_baseline.training_paths import TrainingPaths, JOURNAL, INDEX, episodes, read_index, check_walks, walk_episode


# Exercise the real path journal with a minimal simulated crowd, avoiding USD and GPU dependencies.
class Backend:
    pose_source = "ground-truth"

    def __init__(self):
        crowd = self.pedestrians = object.__new__(Pedestrians)
        crowd.names = ["walker"]
        crowd.positions = np.zeros((1, 3))
        crowd.navigation = SimpleNamespace(seed=lambda *args: None)
        crowd._write_transforms = lambda **kw: None
        crowd._path = lambda p: np.array([p.copy(), p + [.09, 0, 0]])

    def reset(self, *, seed, crowd_seed):
        crowd = {"positions": [[0., 0., 0.]], "speeds": [1.], "waypoints": [1],
                 "paths": [[[0., 0., 0.], [.08, 0., 0.]]]}
        return self.start_round(None, crowd, crowd_seed, [[0., 1., 0.], [1., 1., 0.]], None)

    def start_round(self, start, crowd, seed, route, continuations):
        self.pedestrians.restore(crowd, seed, continuations)
        self.route = np.asarray(route)
        return self.sensors()

    def round_start(self, route):
        return dict(position=route[0].tolist(), orientation_wxyz=[1., 0., 0., 0.])

    def sensors(self):
        return {"lidar": self.pedestrians.positions.copy(), "goal": np.ones(2)}, {"pose": np.zeros(4)}

    def step(self, end=False):
        for _ in range(6):
            self.pedestrians.step(1 / 60)
        obs, info = self.sensors()
        return obs, .5, end, False, info


class TestPaths(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "source"
        self.out.mkdir()
        self.replay = self.root / "replay"
        self.replay.mkdir()

    def capture(self, replay=False):
        b = Backend()
        if replay:
            b.reset = lambda **kw: self.fail("sampled a new route")
            b.pedestrians._path = lambda p: self.fail("sampled a new walk")
        p = TrainingPaths(b, self.replay if replay else self.out, 3, 10, self.out if replay else None)
        p.reset(123, 456)
        p.record([1, 0], b.step())
        p.record([0, 0], b.step(end=True))
        p.reset(789, 101)
        p.record([0, 1], b.step())
        p.close(True)

    # Check the incomplete final episode too. Replaying only terminal episodes would silently drop
    # training actions.
    def test_exact_frozen_walk_and_partial_episode(self):
        self.capture()
        self.capture(True)
        rows = list(episodes(self.out))
        self.assertEqual(rows, list(episodes(self.replay)))
        self.assertEqual([len(x["steps"]) for x in rows], [2, 1])
        self.assertEqual(read_index(self.out), read_index(self.replay))
        self.assertEqual(check_walks(self.out), dict(episodes=2, ticks=18, pedestrians=1, continuations=3))
        rows[0]["crowd"]["speeds"][0] *= .99
        with self.assertRaisesRegex(ValueError, "trace mismatch"):
            list(walk_episode(rows[0]))
        self.assertEqual(rows[1]["crowd"]["positions"], [[0., 0., 0.]])

    def test_unsealed_interruption(self):
        b = Backend()
        p = TrainingPaths(b, self.out, 4, 10)
        p.reset(1, 2)
        p.record([1, 0], b.step())
        p.close(False)
        self.assertFalse((self.out / INDEX).exists())
        self.assertEqual(len(list(episodes(self.out))), 1)

    def test_bad_checkpoint_inputs_and_seed(self):
        self.capture()
        with self.assertRaisesRegex(ValueError, "settings"):
            TrainingPaths(Backend(), self.replay, 3, 12, self.out)
        with (self.out / JOURNAL).open("ab") as f:
            f.write(b"altered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            TrainingPaths(Backend(), self.replay, 3, 10, self.out)

    def test_first_action_difference(self):
        self.capture()
        b = Backend()
        p = TrainingPaths(b, self.replay, 3, 10, self.out)
        p.reset(123, 456)
        with self.assertRaisesRegex(ValueError, "action 1: command"):
            p.record([0, 0], b.step())
        p.close(False)
        self.assertFalse((self.replay / INDEX).exists())


if __name__ == "__main__":
    unittest.main()
