"""Exercise the actual CLI and tour accounting without starting Isaac or PPO."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drl_baseline.evaluation_manifest import (PROTOCOL, ROUND_DIGESTS, SCHEMA, ManifestError, load,
                                              seal, write)
from drl_baseline.ppo_config import StepLearningRate
from drl_baseline.sequential import EvaluationAborted, InfrastructureFault, evaluate, summarize


def fixture():
    """One continuous 25-target line, with four empty round identities."""
    return seal({
        "schema": SCHEMA, "purpose": "diagnostic", "manifest_id": "test",
        "protocol": PROTOCOL, "generator": {},
        "environment": {"scene": "scene", "scene_sha256": "a", "crowd_config": "config",
                        "crowd_config_sha256": "b", "crowd_count": 0},
        "robot_start": {"position": [0, 0, 0], "orientation_wxyz": [1, 0, 0, 0]},
        "targets": [{"index": n, "route": [[n - 1, 0, 0], [n, 0, 0]], "goal": [n, 0, 0]}
                    for n in range(1, 26)],
        "rounds": [{"round": n, "crowd_seed": n, "crowd_continuation_seed": n + 4,
                    "crowd": {"positions": [], "speeds": [], "paths": [], "waypoints": []}}
                   for n in range(1, 5)],
    })


# A deterministic simulator stand-in lets each test control endings and faults independently of the
# policy.
class Backend:
    """Track physical continuity and inject a deterministic target outcome."""

    def __init__(self, fail_at=None, reset_fault=None, lidar=0.0, crowd_x=0.0):
        self.resets = 0
        self.transitions = []
        self.fail_at = fail_at
        self.reset_fault = reset_fault
        self.observation = {"lidar": np.full((1, 2, 2), lidar, np.float32), "goal": np.zeros(2, np.float32)}
        self.crowd_x = crowd_x

    def crowd_state(self):
        return np.array([[self.crowd_x + self.time, 0.0, 0.0, 1.0]])

    def start_round(self, robot_start, crowd, seed, route, continuations=None):
        self.resets += 1
        self.time = self.x = 0
        if self.reset_fault is not None:
            raise self.reset_fault
        return self.set_target(route)

    def set_target(self, route):
        self.target, self.y = route[-1][:2]
        self.transitions.append((self.x, self.target))
        return self.observation, {"time_s": self.time, "pose": [self.x, self.y, 0, 0]}

    def step(self, action):
        self.time += 0.1
        self.x = self.target - 0.2
        collision = self.target == self.fail_at
        return self.observation, 1, True, False, {
            "time_s": self.time, "pose": [self.x, self.y, 0, 0], "collision": collision,
            "is_success": not collision, "timeout": False, "contact": collision,
            "clearance_m": 0.2 if collision else 1.0, "reward_components": {"goal": 1},
        }


class TourTests(unittest.TestCase):
    def test_full_round_covers_25_two_minute_targets_and_preserves_old_walks(self):
        from types import SimpleNamespace
        from drl_baseline.evaluation_manifest import ROUND_BUDGET_S, validate
        from drl_baseline.hospital_navigation import Pedestrians
        from drl_baseline.qualify_geometry import extend_panel

        self.assertEqual(PROTOCOL["target_deadline_actions"], 1200)
        self.assertEqual(ROUND_BUDGET_S, 3000)
        old = fixture()
        old["environment"]["crowd_count"] = 1
        old["protocol"] = dict(
            PROTOCOL, target_deadline_actions=600,
            round_start="restore robot start and frozen crowd state; settle 30 physics ticks with a static crowd; clear history; one scan",
        )
        # A longer deadline alone cannot qualify a single-scan panel for today's observations.
        with self.assertRaisesRegex(ManifestError, "protocol"):
            validate(seal(dict(old, protocol=dict(old["protocol"], target_deadline_actions=1200))))
        for i, spec in enumerate(old["rounds"]):
            spec.update(crowd=dict(positions=[[i, 0, 0]], speeds=[1], waypoints=[1],
                                   paths=[[[i, 0, 0], [1000, 0, 0]]]),
                        continuation_seconds=1500, continuations=[[[[1000, 0, 0], [2000, 0, 0]]]])
        old = seal(dict(old, purpose="formal", split="test"))
        from drl_baseline.evaluation_manifest import load_test_for_extension
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "old.json"
            source.write_text(json.dumps(old))
            self.assertEqual(load_test_for_extension(source), old)
            source.write_text(json.dumps(seal(dict(old, split="validation"))))
            with self.assertRaisesRegex(ManifestError, "formal test"):
                load_test_for_extension(source)
        with self.assertRaisesRegex(ManifestError, "protocol"):
            validate(old)
        crowd = Pedestrians.__new__(Pedestrians)
        crowd.navigation = SimpleNamespace(seed=lambda *args: None)
        crowd._path = lambda start: np.stack([start, start + [500., 0., 0.]])
        extended = extend_panel(SimpleNamespace(pedestrians=crowd), old)
        self.assertEqual(extended["extended_from_sha256"], old["sha256"])
        for spec, original in zip(extended["rounds"], old["rounds"]):
            self.assertEqual(spec["continuation_seconds"], 3000)
            self.assertEqual(len(original["continuations"][0]), 1)
            self.assertEqual(spec["continuations"][0][:1], original["continuations"][0])
            self.assertEqual(spec["continuations"][0][1][0], [2000., 0., 0.])
        extended["rounds"][0]["continuations"] = old["rounds"][0]["continuations"]
        with self.assertRaisesRegex(ManifestError, "distance"):
            validate(seal(extended))

    def test_continuity_and_metrics(self):
        backend = Backend()
        rounds, invalidated = evaluate(backend, lambda _: [0, 0], fixture())
        self.assertEqual(backend.resets, 4)
        self.assertEqual(backend.transitions[:3], [(0, 1), (0.8, 2), (1.8, 3)])
        self.assertEqual(len(backend.transitions), 100)
        self.assertEqual(summarize(rounds, invalidated)["success_coverage"], 1)
        self.assertEqual(rounds[0]["targets"][0]["reward_components"], {"goal": 1})

    def test_failure_retains_the_scheduled_suffix(self):
        rounds, invalidated = evaluate(Backend(fail_at=2), lambda _: [0, 0], fixture())
        result = summarize(rounds, invalidated)
        self.assertEqual((result["scheduled"], result["attempted"], result["unattempted"]), (100, 8, 92))
        self.assertEqual((result["success_coverage"], result["failure_rate_over_attempted"]), (0.04, 0.5))
        self.assertEqual((result["contact_flags"], result["clearance_flags"]), (4, 4))

    def test_invalidations_are_emitted_even_if_replays_exhaust(self):
        journal = []
        with self.assertRaises(EvaluationAborted):
            evaluate(Backend(reset_fault=InfrastructureFault("clock stalled")), lambda _: None,
                     fixture(), max_replays=1, on_round=journal.append)
        self.assertEqual([row["attempt"] for row in journal], [1, 2])
        self.assertTrue(all(row["status"] == "invalidated" for row in journal))

    def test_explicit_infrastructure_fault_replays_the_same_round_once(self):
        class FailsFirstStart(Backend):
            def start_round(self, *args, **kwargs):
                if self.resets == 0:
                    self.resets += 1
                    raise InfrastructureFault("first start failed")
                return super().start_round(*args, **kwargs)

        backend, journal = FailsFirstStart(), []
        rounds, invalidated = evaluate(backend, lambda _: [0, 0], fixture(), on_round=journal.append)
        self.assertEqual([(row["round"], row["attempt"], row["status"]) for row in journal[:2]],
                         [(1, 1, "invalidated"), (1, 2, "complete")])
        self.assertEqual([row["round"] for row in rounds], [1, 2, 3, 4])
        result = summarize(rounds, invalidated)
        self.assertEqual((result["scheduled"], result["successful"], result["failed"],
                          result["invalidated_round_attempts"]), (100, 100, 0, 1))

    # A scripted command can ignore the scan. Verify input and pedestrian hashes separately from the
    # robot path.
    def test_observation_and_crowd_digests_see_changes_the_robot_trace_misses(self):
        def digests(**changes):
            first = evaluate(Backend(**changes), lambda _: [0, 0], fixture())[0][0]
            self.assertEqual(first["samples"], 50)  # 25 target starts and 25 actions
            return {name: first[name] for name in ROUND_DIGESTS}

        reference = digests()
        self.assertEqual(digests(), reference)
        self.assertEqual(digests(crowd_x=1e-8), reference)  # below the six-decimal resolution
        for changes, expected in (({"lidar": 0.1}, "observation_sha256"), ({"crowd_x": 1e-5}, "crowd_sha256")):
            changed = digests(**changes)
            self.assertEqual([name for name in ROUND_DIGESTS if changed[name] != reference[name]], [expected])

    def test_policy_error_is_not_replayed(self):
        backend = Backend(reset_fault=ValueError("malformed reset"))
        with self.assertRaisesRegex(ValueError, "malformed reset"):
            evaluate(backend, lambda _: None, fixture())
        self.assertEqual(backend.resets, 1)

    def test_manifest_is_immutable_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            expected = fixture()
            write(path, expected)
            self.assertEqual(load(path), expected)
            with self.assertRaises(ManifestError):
                write(path, expected)
            path.write_text(path.read_text().replace('"test"', '"changed"'))
            with self.assertRaisesRegex(ManifestError, "hash mismatch"):
                load(path)

    def test_learning_rate_and_historical_boundary(self):
        current = StepLearningRate(512000)
        self.assertTrue(all(current(1 - k / 1000) == .0003 for k in range(1001)))
        schedule = StepLearningRate(512000, initial=.001)
        for actions, expected in ((255999, 0.001), (256000, 0.0003), (256001, 0.0003)):
            self.assertEqual(schedule(1 - actions / 512000), expected)

    def test_training_and_tour_fail_before_isaac_without_manifest(self):
        for mode, expected in (("train", "frozen formal"), ("evaluate-sequential", "requires --evaluation-manifest")):
            with self.subTest(mode=mode):
                result = subprocess.run(
                    [sys.executable, "-m", "drl_baseline.train", mode, "--meng",
                     "--portable-root", "/unused", "--output", "/unused/output", "--seed", "10"],
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(expected, result.stderr)

    def test_legacy_lookahead_cannot_qualify_the_new_protocol(self):
        from drl_baseline.evaluation_manifest import validate

        legacy = seal(dict(fixture(), protocol=dict(PROTOCOL, lookahead_m=1.)))
        with self.assertRaisesRegex(ManifestError, "protocol"):
            validate(legacy)

    def test_progress_clamps_long_segments_and_preserves_a_corner(self):
        from drl_baseline.route_progress import RouteProgress

        progress = RouteProgress([[0, 0], [0, 0], [5, 0], [5, 2]])
        self.assertEqual(progress.update([5, 0]), 2)
        self.assertEqual(progress.update([1, 0]), 2)
        self.assertEqual(progress.update([5, 0]), 4)
        self.assertEqual(progress.update([5, 0.25]), 5.25)
        self.assertEqual(PROTOCOL["lookahead_m"], .5)
        self.assertEqual(progress.lookahead, PROTOCOL["lookahead_m"])
        self.assertEqual(progress.sub_goal.tolist(), [5, .75])
        self.assertEqual(progress.update([5, 2]), 7)
        self.assertEqual(progress.sub_goal.tolist(), [5, 2])

    def test_density_template_preserves_exact_target_geometry(self):
        from types import SimpleNamespace
        from drl_baseline.train import freeze_tour

        template = fixture()
        class EmptyCrowd:
            def reset(self, seed, robot_start):
                self.seed = seed

            def snapshot(self):
                return {"positions": [], "speeds": [], "paths": [], "waypoints": []}

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new-tour.json"
            args = SimpleNamespace(tour_template=template, seed=10, output=output, purpose="diagnostic")
            freeze_tour(SimpleNamespace(pedestrians=EmptyCrowd()), args, template["environment"])
            frozen = load(output)
            self.assertEqual(frozen["targets"], template["targets"])
            self.assertEqual(frozen["robot_start"], template["robot_start"])
            self.assertEqual(frozen["generator"]["source_sha256"], template["sha256"])


# Each policy contributes one set of rates. Early failures change how many targets were attempted
# but leave the scheduled count fixed.
class AggregationTests(unittest.TestCase):
    """Four policy summaries for one condition become per-seed rows and across-seed statistics."""

    SEEDS = (10, 3407, 1337, 2023)

    def summaries(self):
        shared = {"manifest_sha256": "m", "manifest_id": "validation", "manifest_file_sha256": "f",
                  "split": "validation", "environment": {"crowd_count": 34}, "trace_scope": "scope",
                  "compatibility": {"device": "cpu"}, "replay_receipt_file_sha256": "r"}
        documents = []
        for seed, fail_at in zip(self.SEEDS, (None, 2, 2, 6)):
            rounds, invalidated = evaluate(Backend(fail_at=fail_at), lambda _: [0, 0], fixture())
            documents.append({**shared, "rounds": rounds, "invalidated_rounds": invalidated,
                              "metrics": summarize(rounds, invalidated),
                              "policy": {"kind": "checkpoint", "seed": seed, "sha256": f"c{seed}",
                                         "training_record_sha256": f"t{seed}",
                                         "scope": {"relation": "training-time-split"}}})
        return json.loads(json.dumps(documents))

    def test_rates_use_scheduled_and_attempted_denominators_per_policy(self):
        from drl_baseline.reporting import aggregate_seeds

        table = aggregate_seeds(self.summaries()[::-1], self.SEEDS)
        self.assertEqual([row["seed"] for row in table["seeds"]], list(self.SEEDS))
        self.assertEqual([row["success_coverage"] for row in table["seeds"]], [1.0, 0.04, 0.04, 0.2])
        self.assertEqual([row["collision_rate_over_attempted"] for row in table["seeds"]], [0, 0.5, 0.5, 1 / 6])
        coverage = table["across_seeds"]["success_coverage"]
        self.assertEqual(coverage["n"], 4)
        self.assertAlmostEqual(coverage["mean"], 0.32)
        self.assertAlmostEqual(coverage["sd"], 0.2112 ** 0.5)  # sample SD of 1, 0.04, 0.04, 0.2
        self.assertEqual(table["pooled_counts"]["scheduled"], 400)
        self.assertEqual(table["pooled_counts"]["attempted"], 100 + 8 + 8 + 24)

    def test_incomparable_or_edited_summaries_are_rejected(self):
        from drl_baseline.reporting import aggregate_seeds

        def changed(mutate):
            documents = self.summaries()
            mutate(documents)
            return documents

        cases = (
            (lambda d: d.pop(), "one per seed"),
            (lambda d: d[1].update(manifest_sha256="other"), "manifest_sha256"),
            (lambda d: d[2].update(replay_receipt_file_sha256="other"), "replay_receipt_file_sha256"),
            (lambda d: d[3]["policy"].update(seed=10), "exactly one summary"),
            (lambda d: d[3]["policy"].update(seed=7), "exactly the seeds"),
            (lambda d: d[0]["policy"].update(kind="scripted"), "learned-policy"),
            (lambda d: d[1]["metrics"].update(successful=99), "do not follow"),
            (lambda d: d[1]["policy"].update(scope={"relation": "different-scene"}), "relate differently"),
        )
        for mutate, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                aggregate_seeds(changed(mutate), self.SEEDS)
