"""Non-learning regressions for the formal audit gates."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from drl_baseline.evaluation_manifest import (
    COMPATIBILITY_POLICY, REQUIRED_MODULES, TRACE_SCOPE, FormalGateError, file_sha256, replay_receipt,
    require_formal, seal,
)
from drl_baseline.ppo_config import MENG_POLICY_CLASS, MENG_PPO, StepLearningRate, meng_policy_kwargs
from drl_baseline.provenance import (
    CHECKPOINT_SCHEMA, evaluation_scope, record_checkpoint, training_block, verify_checkpoint,
    write_run_parameters,
)
from drl_baseline.sequential import evaluate
from test_sequential import Backend, fixture

ACTIONS = MENG_PPO["total_timesteps"]


ENVIRONMENT = {"scene_sha256": "1" * 64, "crowd_config_sha256": "2" * 64, "asset_lock_sha256": "b" * 64}


# Translate the entire test route so a second split can be made without altering the adjacency or
# ordering of its legs.
def formal(split, y=0.0, environment=ENVIRONMENT):
    """A sealed formal tour; y moves the whole line so two splits have different geometry."""
    manifest = fixture()
    manifest.update(purpose="formal", split=split)
    manifest["robot_start"]["position"][1] = y
    for target in manifest["targets"]:
        target["goal"][1] = y
        for point in target["route"]:
            point[1] = y
    for spec in manifest["rounds"]:
        spec.update(continuations=[], continuation_seconds=3000)
    manifest["environment"].update(asset_coverage="complete", **environment)
    return seal(manifest)


# This fixture exercises the evidence chain using synthetic metadata and placeholder bytes. It never
# trains or deserialises a model.
def production_run(output, mutate=None):
    """Write the files a completed Meng training run leaves next to its checkpoint."""
    checkpoint = output / "turtlebot4_ppo.zip"
    checkpoint.write_bytes(b"fixture checkpoint bytes")
    for name, content in (("scene.usda", "scene"), ("config.yaml", "crowd"),
                          ("assets.json", json.dumps({"sha256": "b" * 64}))):
        (output / name).write_text(content)
    environment = {"scene_sha256": file_sha256(output / "scene.usda"),
                   "crowd_config_sha256": file_sha256(output / "config.yaml"), "asset_lock_sha256": "b" * 64}
    splits = {}
    for name, y in (("test", 0.0), ("validation", 50.0)):
        path = output / f"{name}.json"
        path.write_text(json.dumps(formal(name, y, environment)))
        splits[name] = (formal(name, y, environment), path)
    inputs = {"scene": output / "scene.usda", "crowd_config": output / "config.yaml",
              "evaluation_manifest": splits["test"][1], "validation_manifest": splits["validation"][1],
              "asset_lock": output / "assets.json"}
    documents = {
        "parameters": {"meng": True, "seed": 10, "steps": ACTIONS, "episode_max_steps": 1200,
                       "crowd_count": 34, "scene_sha256": file_sha256(inputs["scene"])},
        "config": {**MENG_PPO, "algorithm": "PPO", "seed": 10, "policy_kwargs": meng_policy_kwargs(),
                   "policy_class": MENG_POLICY_CLASS,
                   "learning_rate": StepLearningRate(ACTIONS).describe()},
        "provenance": {
            "source": {"clean": True, "dirty_paths": [], "commit": "c" * 40,
                       "package_sha256": {name: "f" * 64 for name in REQUIRED_MODULES}},
            "runtime": {"python": "3.12", "platform": "Linux", "numpy": "2", "torch": "2",
                        "stable_baselines3": "2.9.2", "gymnasium": "1.2.3",
                        "isaac_sim": {"root": "/opt", "version": "6.0.1"}},
            "files_sha256": {label: file_sha256(path) for label, path in inputs.items()},
        },
        "routes": [{"episode": n, "route": [[0, 9, 0], [5, 9, 0]], "held_out_endpoint_conflict": False}
                   for n in (1, 2, 3)],
        "environment": {**environment, "crowd_count": 34},
        "model": SimpleNamespace(seed=10, num_timesteps=ACTIONS),
    }
    if mutate:
        mutate(documents)
    parameters = write_run_parameters(output, documents["parameters"])
    (output / "effective-config.json").write_text(json.dumps(documents["config"]))
    (output / "provenance.json").write_text(json.dumps({**documents["provenance"], "parameters": parameters}))
    (output / "training-routes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in documents["routes"]))
    (output / "training-actions.jsonl").write_text("{}\n" * documents["model"].num_timesteps)
    training = training_block(documents["environment"], splits,
                              {"episodes": len(documents["routes"]), "actions": documents["model"].num_timesteps},
                              output, documents["model"].num_timesteps)
    record_checkpoint(output, documents["model"], checkpoint, training)
    return checkpoint


# Receipts must reject disagreements in any of the robot, observation or crowd traces, even when the
# final outcome is identical.
class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.manifest = formal("validation")
        self.identity = {
            "policy": COMPATIBILITY_POLICY, "package_sha256": {name: "a" * 64 for name in REQUIRED_MODULES},
            "runtime": {name: "1.0" for name in
                        ("python", "isaac_sim", "numpy", "torch", "stable_baselines3", "gymnasium")},
            "gpu": "RTX 5090", "driver": "verified-driver", "device": "cpu", "platform": "Linux",
        }
        rounds, invalidated = evaluate(Backend(fail_at=2), lambda _: [0, 0], self.manifest)
        self.first = {
            "manifest_sha256": self.manifest["sha256"], "environment": self.manifest["environment"],
            "process": {"run_id": "first"}, "policy": {"kind": "scripted"}, "trace_scope": TRACE_SCOPE,
            "compatibility": self.identity, "rounds": rounds, "invalidated_rounds": invalidated,
        }
        self.second = copy.deepcopy(self.first)
        self.second["process"]["run_id"] = "second"

    def test_receipt_records_bounded_coverage_and_checks_compatibility(self):
        receipt = replay_receipt(self.manifest, self.first, self.second)
        self.assertEqual(receipt["coverage"][0], {"round": 1, "attempted": 2, "actions": 2, "samples": 4})
        self.assertEqual(set(receipt["runs"][0]["rounds"][0]),
                         {"trace_sha256", "observation_sha256", "crowd_sha256"})
        require_formal(self.manifest, receipt, self.manifest["environment"], self.identity)
        changed_module = {**self.identity["package_sha256"], "sequential.py": "b" * 64}
        for change in ({"driver": "new"}, {"package_sha256": changed_module}):
            with self.subTest(change=change), self.assertRaisesRegex(FormalGateError, "requalification"):
                require_formal(self.manifest, receipt, self.manifest["environment"], {**self.identity, **change})
        with self.assertRaisesRegex(FormalGateError, "incomplete"):
            require_formal(self.manifest, receipt, self.manifest["environment"],
                           {**self.identity, "package_sha256": {"sequential.py": "a" * 64}})
        with self.assertRaisesRegex(FormalGateError, "v3"):
            require_formal(self.manifest, {"schema": "drl_baseline.meng_replay_receipt/2"},
                           self.manifest["environment"], self.identity)
        with self.assertRaisesRegex(FormalGateError, "validation or test"):
            require_formal(seal({**self.manifest, "split": None}), receipt,
                           self.manifest["environment"], self.identity)

    def test_round_ids_hashes_and_all_target_records_are_required(self):
        mutations = (
            (lambda r: r["rounds"][1].update(round=1), "round 2"),
            (lambda r: r["rounds"][0].pop("trace_sha256"), "round 1"),
            (lambda r: r["rounds"][0].pop("observation_sha256"), "round 1"),
            (lambda r: r["rounds"][0].update(crowd_sha256="not-a-hash"), "round 1"),
            (lambda r: r["rounds"][0].update(samples=5), "sample count"),
            (lambda r: r["rounds"][0]["targets"].pop(), "all 25"),
            (lambda r: r["rounds"][0]["targets"][0].update(target=2), "out of order"),
            (lambda r: r["rounds"][0]["targets"][0].update(outcome="timeout"), "deadline"),
            (lambda r: r["rounds"][0]["targets"][0].update(final_goal_distance_m=.3), "goal tolerance"),
            (lambda r: r["rounds"][0]["targets"][0].update(clearance_breach=True), "inconsistent"),
            (lambda r: r["rounds"][0]["targets"][2].update(status="attempted"), "unattempted"),
        )
        for mutate, message in mutations:
            with self.subTest(message=message):
                # Apply the same corruption to both inputs, so digest equality cannot detect it.
                first, second = copy.deepcopy(self.first), copy.deepcopy(self.second)
                mutate(first)
                mutate(second)
                with self.assertRaisesRegex(FormalGateError, message):
                    replay_receipt(self.manifest, first, second)

    def test_equal_trace_does_not_hide_changed_target_records(self):
        self.second["rounds"][0]["targets"][0]["return"] += 1
        with self.assertRaisesRegex(FormalGateError, "target records differ"):
            replay_receipt(self.manifest, self.first, self.second)

    def test_equal_robot_trace_does_not_hide_a_different_crowd_or_observation(self):
        for name in ("observation_sha256", "crowd_sha256"):
            second = copy.deepcopy(self.second)
            second["rounds"][3][name] = "e" * 64
            with self.subTest(name=name), self.assertRaisesRegex(FormalGateError, f"round 4: {name} differ"):
                replay_receipt(self.manifest, self.first, second)

    def test_backend_contract_violation_is_not_replayed(self):
        class Truncates(Backend):
            def step(self, action):
                obs, reward, _, _, info = super().step(action)
                return obs, reward, False, True, info

        backend, events = Truncates(), []
        with self.assertRaisesRegex(RuntimeError, "terminate, not truncate"):
            evaluate(backend, lambda _: [0, 0], fixture(), on_round=events.append)
        self.assertEqual(backend.resets, 1)
        self.assertEqual([event["status"] for event in events], ["error"])

    def test_interrupted_test_tour_preserves_access_and_journal(self):
        from unittest.mock import patch

        from drl_baseline.train import evaluate_tour

        class InterruptedBackend(Backend):
            def start_round(self, robot_start, crowd, seed, route, continuations=None):
                if self.resets == 1:
                    raise RuntimeError("interrupted after the first round")
                return super().start_round(robot_start, crowd, seed, route, continuations)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "test.json"
            manifest = formal("test")
            path.write_text(json.dumps(manifest))
            args = SimpleNamespace(checkpoint=None, evaluation_manifest=path, output=root / "run",
                                   final_test=True, evaluator_identity={"compatibility": self.identity})
            with (patch("drl_baseline.sequential.route_follow_policy", return_value=[0, 0]),
                  self.assertRaisesRegex(RuntimeError, "interrupted")):
                evaluate_tour(InterruptedBackend(fail_at=2), args, manifest, manifest["environment"])
            access = json.loads((args.output / "run.json").read_text())
            self.assertEqual((access["split"], access["final_test"]), ("test", True))
            self.assertEqual(access["manifest_file_sha256"], file_sha256(path))
            journal = [json.loads(line) for line in (args.output / "round-attempts.jsonl").read_text().splitlines()]
            self.assertEqual([row["status"] for row in journal], ["complete", "error"])
            self.assertFalse((args.output / "summary.json").exists())

    def test_checkpoint_access_is_recorded_before_the_policy_is_loaded(self):
        from unittest.mock import patch

        from drl_baseline.train import evaluate_tour

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "validation.json"
            path.write_text(json.dumps(self.manifest))
            receipt = root / "receipt.json"
            receipt.write_text("{}")
            record = {"checkpoint_sha256": "c" * 64, "sha256": "d" * 64, "seed": 10, "actions": ACTIONS}
            args = SimpleNamespace(checkpoint=root / "missing.zip", evaluation_manifest=path, output=root / "run",
                                   device="cpu", replay_receipt=receipt, training_record=record,
                                   evaluation_scope={"relation": "training-time-split"},
                                   evaluator_identity={"compatibility": self.identity})
            with (patch("stable_baselines3.PPO.load", side_effect=RuntimeError("cannot load")),
                  self.assertRaisesRegex(RuntimeError, "cannot load")):
                evaluate_tour(Backend(), args, self.manifest, self.manifest["environment"])
            access = json.loads((args.output / "run.json").read_text())
            self.assertEqual(access["policy"], {"kind": "checkpoint", "sha256": "c" * 64,
                                                "training_record_sha256": "d" * 64, "seed": 10, "actions": ACTIONS,
                                                "scope": {"relation": "training-time-split"}})
            self.assertFalse((args.output / "round-attempts.jsonl").exists())


# Test each link separately. A matching checkpoint digest cannot by itself establish the training
# budget or route exclusions.
class CheckpointTests(unittest.TestCase):
    def test_record_binds_training_files_journals_and_checkpoint_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = production_run(output)
            record = verify_checkpoint(checkpoint, (10,))
            self.assertEqual(record["schema"], CHECKPOINT_SCHEMA)
            self.assertEqual(record["checkpoint_sha256"], file_sha256(checkpoint))
            self.assertEqual(record["training"]["holdout"]["episodes"], 3)
            self.assertEqual(record["training"]["journals"]["training-actions.jsonl"]["rows"], ACTIONS)
            routes = output / "training-routes.jsonl"
            original = routes.read_text()
            routes.write_text(original + "\n")
            with self.assertRaisesRegex(FormalGateError, "training-routes.jsonl changed"):
                verify_checkpoint(checkpoint, (10,))
            routes.write_text(original)
            verify_checkpoint(checkpoint, (10,))
            with self.assertRaisesRegex(FormalGateError, "seed is not one of"):
                verify_checkpoint(checkpoint, (3407,))
            checkpoint.write_bytes(b"changed")
            with self.assertRaisesRegex(FormalGateError, "checkpoint bytes"):
                verify_checkpoint(checkpoint, (10,))

    def test_malformed_training_evidence_cannot_enter_formal_evaluation(self):
        def source(**changes):
            return lambda d: d["provenance"]["source"].update(changes)

        cases = (
            (source(commit="reviewed"), "full Git object id"),
            (source(clean=False), "clean revision"),
            (source(dirty_paths=[" M Code/x.py"]), "clean revision"),
            (source(package_sha256={"train.py": "f" * 64}), "package hashes"),
            (source(package_sha256={name: "not-a-hash" for name in REQUIRED_MODULES}), "package hashes"),
            (lambda d: d["provenance"]["files_sha256"].update(asset_lock="not-a-hash"), "input hashes"),
            (lambda d: d["provenance"]["files_sha256"].pop("validation_manifest"), "input hashes"),
            (lambda d: d["provenance"]["runtime"].update(torch="unavailable: ImportError"), "runtime identity"),
            (lambda d: d["provenance"]["runtime"].update(isaac_sim=None), "runtime identity"),
            (lambda d: d["parameters"].update(seed=True), "seed differs"),
            (lambda d: d["parameters"].update(episode_max_steps=300), "full Meng recipe"),
            (lambda d: d["parameters"].update(episode_max_steps=600), "full Meng recipe"),
            (lambda d: d["config"]["policy_kwargs"].pop("features_extractor_kwargs"), "full Meng recipe"),
            (lambda d: d["config"]["policy_kwargs"]["features_extractor_kwargs"].pop("goal_units"),
             "full Meng recipe"),
            (lambda d: d["config"].pop("policy_class"), "full Meng recipe"),
            (lambda d: d["config"].update(policy_class="stable_baselines3.common.policies.MultiInputActorCriticPolicy"),
             "full Meng recipe"),
            (lambda d: d["config"].update(batch_size=512), "full Meng recipe"),
            (lambda d: d["config"].update(target_kl=None), "full Meng recipe"),
            (lambda d: d["config"]["learning_rate"].update(initial=.001), "full Meng recipe"),
            (lambda d: d["config"].update(learning_rate=0.001), "full Meng recipe"),
            (lambda d: d["parameters"].update(crowd_count=0), "training environment disagrees"),
            (lambda d: d["environment"].update(scene_sha256="9" * 64), "training environment disagrees"),
            (lambda d: d["environment"].update(asset_lock_sha256="lock"), "training environment disagrees"),
            (lambda d: setattr(d["model"], "num_timesteps", 16), "final full-budget"),
        )
        for mutate, message in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                checkpoint = production_run(Path(directory), mutate)
                with self.assertRaisesRegex(FormalGateError, message):
                    verify_checkpoint(checkpoint, (10,))

    def test_older_or_fixture_records_and_damaged_journals_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = production_run(output)
            record = json.loads((output / "checkpoint-record.json").read_text())
            for change, message in (({"schema": "drl_baseline.meng_checkpoint/1"}, "older records"),
                                    ({"training": None}, "no Meng training block"),
                                    ({"seed": 3407}, "seed differs")):
                (output / "checkpoint-record.json").write_text(json.dumps(seal({**record, **change})))
                with self.subTest(message=message), self.assertRaisesRegex(FormalGateError, message):
                    verify_checkpoint(checkpoint, (10, 3407))
            (output / "checkpoint-record.json").write_text(json.dumps({**record, "actions": 1}))
            with self.assertRaisesRegex(FormalGateError, "digest mismatch"):
                verify_checkpoint(checkpoint, (10,))
        for rows, message in (
            ([{"episode": 1, "route": [[0, 0, 0], [1, 0, 0]], "held_out_endpoint_conflict": True}], "held-out pair"),
            ([{"episode": 2, "route": [[0, 9, 0], [5, 9, 0]], "held_out_endpoint_conflict": False}], "out of order"),
            ([{"episode": 1, "route": [[0, 9, 0]], "held_out_endpoint_conflict": False}], "malformed"),
        ):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex((RuntimeError, ValueError), message):
                    production_run(Path(directory), lambda d: d.update(routes=rows))
                self.assertFalse((Path(directory) / "checkpoint-record.json").exists())

    def test_training_audit_recomputes_endpoint_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            row = {"episode": 1, "route": [[0, 0, 0], [1, 0, 0]],
                   "held_out_endpoint_conflict": False}
            with self.assertRaisesRegex(ValueError, "incorrect held-out flag"):
                production_run(Path(directory), lambda d: d.update(routes=[row]))
            self.assertFalse((Path(directory) / "checkpoint-record.json").exists())

    def test_tour_must_be_one_the_training_excluded_or_a_different_scene(self):
        with tempfile.TemporaryDirectory() as directory:
            record = verify_checkpoint(production_run(Path(directory)), (10,))
            validation = json.loads((Path(directory) / "validation.json").read_text())
        trained = {key: validation["environment"][key] for key in ENVIRONMENT}

        def environment(**changes):
            return {**trained, "crowd_count": 34, **changes}

        scope = evaluation_scope(record, validation, environment())
        self.assertEqual((scope["relation"], scope["split"]), ("training-time-split", "validation"))
        # A density variant keeps the robot start and targets and changes only the crowd.
        empty = seal({**validation, "manifest_id": "validation-empty"})
        scope = evaluation_scope(record, empty, environment(crowd_count=0))
        self.assertEqual((scope["relation"], scope["training_crowd_count"], scope["evaluation_crowd_count"]),
                         ("same-geometry-condition-variant", 34, 0))
        with self.assertRaisesRegex(FormalGateError, "not excluded"):
            evaluation_scope(record, formal("validation", 7.0, trained), environment())
        with self.assertRaisesRegex(FormalGateError, "test geometry relabelled as validation"):
            evaluation_scope(record, formal("validation", 0.0, trained), environment())
        with self.assertRaisesRegex(FormalGateError, "different asset lock"):
            evaluation_scope(record, validation, environment(asset_lock_sha256="c" * 64))
        scope = evaluation_scope(record, formal("test", 7.0), environment(scene_sha256="8" * 64))
        self.assertEqual(scope["relation"], "different-scene")

    # A tiny learning run exposes auto-reset and reload boundaries without needing a hospital or a
    # full-budget training run.
    def test_trainer_journals_only_learning_and_records_the_run(self):
        import numpy as np
        from stable_baselines3 import PPO
        from unittest.mock import patch

        from drl_baseline import train

        class StubBackend:
            """Five-action episodes on one route; no simulator and no optimizer."""
            navigation = True
            crowd_seed = 123456
            held_out_pairs = []
            sub_goal = np.zeros(2)
            pose_source = "ground-truth"

            def __init__(self):
                from drl_baseline.hospital_navigation import Pedestrians
                self.pedestrians = object.__new__(Pedestrians)
                self.pedestrians.names = []
                self.pedestrians.positions = np.empty((0, 3))
                self.pedestrians.paths = self.pedestrians.waypoints = self.pedestrians.speeds = []

            def round_start(self, route):
                return {"position": route[0].tolist(), "orientation_wxyz": [1., 0., 0., 0.]}

            def observe(self):
                return {"lidar": np.zeros((1, 80, 80), np.float32), "goal": np.zeros(2, np.float32)}

            def reset(self, *, seed=None, crowd_seed=None):
                self.steps = 0
                self.route = np.array([[0.0, 9.0, 0.0], [5.0, 9.0, 0.0]])
                return self.observe(), {"pose": np.zeros(4)}

            def step(self, action):
                for _ in range(6):
                    self.pedestrians.step(1/60)
                self.steps += 1
                ended = self.steps == 5
                return self.observe(), 0.5, ended, False, {
                    "time_s": self.steps / 10, "pose": np.zeros(4), "guidance_xyyaw": np.zeros(3), "reward_components": {"goal": 0.5},
                    "reward_decision": {"visible": [4], "credit": {4: .5}},
                    "contact_body": None, "clearance_m": float("inf"),
                    "collision": False, "contact": False, "is_success": ended, "timeout": False}

        def stepped_without_optimizer(model, total_timesteps, callback=None):
            environment = model.get_env()
            environment.reset()
            for _ in range(total_timesteps):
                environment.step(np.zeros((1, 2), np.float32))
            model.num_timesteps = total_timesteps
            return model

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            splits = {}
            for name, y in (("test", 0.0), ("validation", 50.0)):
                (output / f"{name}.json").write_text(json.dumps(formal(name, y)))
                splits[name] = formal(name, y)
            for name in ("scene.usda", "config.yaml", "assets.json"):
                (output / name).write_bytes(name.encode())
            args = SimpleNamespace(
                output=output, device="cpu", seed=10, rollout=8, batch_size=4, steps=12, checkpoint_every=0,
                scene=output / "scene.usda", crowd_config=output / "config.yaml",
                asset_lock=output / "assets.json", evaluation_manifest=output / "test.json",
                validation_manifest=output / "validation.json", loaded_manifest=splits["test"],
                loaded_validation=splits["validation"],
                recorded_parameters=write_run_parameters(output, {"seed": 10}),
                training_environment={"scene_sha256": "1" * 64, "crowd_config_sha256": "2" * 64,
                                      "asset_lock_sha256": "b" * 64, "crowd_count": 34})
            with patch.object(PPO, "learn", stepped_without_optimizer):
                train.train(StubBackend(), args, None)
            settings = json.loads((output / "effective-config.json").read_text())
            self.assertEqual(settings["target_kl"], .05)
            self.assertEqual(settings["learning_rate"]["initial"], .0003)
            self.assertEqual(settings["learning_rate"]["final"], .0003)
            routes = [json.loads(line) for line in (output / "training-routes.jsonl").read_text().splitlines()]
            actions = (output / "training-actions.jsonl").read_text().splitlines()
            self.assertEqual(json.loads(actions[0])["reward_decision"]["credit"], {"4": .5})
            self.assertIsNone(json.loads(actions[0])["clearance_m"])
            # Twelve learning actions span three episodes; the reload check's reset and step are not journalled.
            self.assertEqual(([row["episode"] for row in routes], len(actions)), ([1, 2, 3], 12))
            record = json.loads((output / "checkpoint-record.json").read_text())
            self.assertEqual((record["schema"], record["actions"]), (CHECKPOINT_SCHEMA, 12))
            from drl_baseline.training_paths import episodes, read_index, JOURNAL
            paths = read_index(output)
            self.assertEqual([len(ep["steps"]) for ep in episodes(output)], [5, 5, 2])
            self.assertEqual(paths["sha256"], record["training"]["journals"][JOURNAL]["sha256"])
            self.assertEqual(paths["actions"], 12)
            self.assertEqual(record["training"]["holdout"],
                             {"rule": "endpoint-pair-within-0.5m-either-direction/1",
                              "episodes": 3, "endpoint_conflicts": 0})
            self.assertEqual(record["training"]["journals"]["training-actions.jsonl"],
                             {"sha256": file_sha256(output / "training-actions.jsonl"), "rows": 12})
            self.assertEqual(record["files_sha256"]["training-routes.jsonl"],
                             file_sha256(output / "training-routes.jsonl"))
            self.assertEqual(record["training"]["splits"]["validation"]["manifest_sha256"],
                             splits["validation"]["sha256"])

    def test_normal_cli_passes_recorded_parameters_into_trainer(self):
        from unittest.mock import patch

        from drl_baseline import isaac_episode, train

        def inspect_training(_, args, scenarios):
            self.assertEqual(args.recorded_parameters, json.loads((args.output / "parameters.json").read_text()))
            self.assertEqual(args.recorded_parameters["seed"], 4)
            self.assertEqual(args.recorded_parameters["episode_max_steps"], 8)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            args = ["train", "train", "--portable-root", directory, "--output", str(output),
                    "--seed", "4", "--episode-steps", "8", "--device", "cpu"]
            app = SimpleNamespace(close=lambda **_: None)
            backend = SimpleNamespace(close=lambda: None)
            with (patch.dict(sys.modules, isaacsim=SimpleNamespace(SimulationApp=lambda _: app)),
                  patch.object(sys, "argv", args), patch.object(isaac_episode, "IsaacEpisode", return_value=backend),
                  patch.object(train, "verify"), patch.object(train, "train", side_effect=inspect_training) as run):
                train.main()
                run.assert_called_once()


class CommandLineWiringTests(unittest.TestCase):
    """Drive main() with a stub simulator so the formal checkpoint path is exercised before any training."""

    IDENTITY = {
        "policy": COMPATIBILITY_POLICY, "package_sha256": {name: "a" * 64 for name in REQUIRED_MODULES},
        "runtime": {name: "1.0" for name in
                    ("python", "isaac_sim", "numpy", "torch", "stable_baselines3", "gymnasium")},
        "gpu": "RTX 5090", "driver": "verified-driver", "device": "cpu", "platform": "Linux",
    }

    def evaluate_from_command_line(self, root, manifest, name):
        from unittest.mock import patch

        from drl_baseline import isaac_episode, provenance, train, usd_assets

        class ClosableBackend(Backend):
            def close(self):
                pass

        environment = {**manifest["environment"], "crowd_count": 0}
        summaries = []
        for run_id in ("first", "second"):
            rounds, invalidated = evaluate(Backend(), lambda _: [0, 0], manifest)
            summaries.append({
                "manifest_sha256": manifest["sha256"], "environment": environment,
                "process": {"run_id": run_id}, "policy": {"kind": "scripted"}, "trace_scope": TRACE_SCOPE,
                "compatibility": {**self.IDENTITY, "pose_source": "ground-truth"}, "rounds": rounds, "invalidated_rounds": invalidated})
        (root / f"{name}.json").write_text(json.dumps(manifest))
        (root / f"{name}-receipt.json").write_text(json.dumps(replay_receipt(manifest, *summaries)))
        output = root / f"{name}-evaluation"
        argv = ["train", "evaluate-sequential", "--meng", "--evaluation-manifest", str(root / f"{name}.json"),
                "--pose-source", "ground-truth", "--device", "cpu",  # Match this historical direct-pose receipt.
                "--checkpoint", str(root / "turtlebot4_ppo.zip"), "--asset-lock", str(root / "assets.json"),
                "--replay-receipt", str(root / f"{name}-receipt.json"),
                "--portable-root", str(root / "kit"), "--output", str(output)]
        policy = SimpleNamespace(num_timesteps=ACTIONS, seed=10, device="cpu",
                                 policy=SimpleNamespace(parameters=lambda: ()),
                                 predict=lambda observation, deterministic: ([0, 0], None))
        application = SimpleNamespace(close=lambda **_: None)
        with (patch.dict(sys.modules, isaacsim=SimpleNamespace(SimulationApp=lambda _: application)),
              patch.object(sys, "argv", argv),
              patch.object(train, "manifest_environment", return_value=environment),
              patch.object(usd_assets, "fingerprint", return_value={"sha256": "b" * 64}),
              patch.object(provenance, "evaluator_identity", return_value={"compatibility": self.IDENTITY.copy()}),
              patch.object(isaac_episode, "IsaacEpisode", return_value=ClosableBackend()) as constructor,
              patch("stable_baselines3.PPO.load", return_value=policy),
              patch("traceback.print_exc")):
            train.main()
            self.assertEqual(constructor.call_args.kwargs["pose_source"], "ground-truth")
        return output

    def test_training_time_split_is_evaluated_and_an_unlinked_tour_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            production_run(root)
            validation = json.loads((root / "validation.json").read_text())
            output = self.evaluate_from_command_line(root, validation, "linked")
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["policy"]["scope"]["relation"], "training-time-split")
            # The fixture trains with "f" hashes and evaluates with "a" hashes: every module is reported.
            self.assertEqual(summary["policy"]["scope"]["modules_changed_since_training"],
                             sorted(REQUIRED_MODULES))
            self.assertEqual((summary["policy"]["seed"], summary["final_test"]), (10, False))
            self.assertEqual(summary["metrics"]["successful"], 100)
            self.assertEqual(json.loads((output / "run.json").read_text())["policy"], summary["policy"])
            unlinked = formal("validation", 7.0, {key: validation["environment"][key] for key in ENVIRONMENT})
            with self.assertRaisesRegex(FormalGateError, "not excluded"):
                self.evaluate_from_command_line(root, unlinked, "unlinked")
            self.assertFalse((root / "unlinked-evaluation").exists())


# Invalid requests should fail before allocating a GPU or opening a reserved evaluation.
class PreflightTests(unittest.TestCase):
    """These command lines must stop in the argument parser, before Isaac is imported."""

    def run_cli(self, *arguments):
        return subprocess.run([sys.executable, "-m", "drl_baseline.train", *arguments, "--portable-root", "/unused"],
                              capture_output=True, text=True)

    def test_test_split_needs_an_explicit_flag_and_checkpoints_need_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("validation", "test"):
                (root / f"{split}.json").write_text(json.dumps(formal(split)))
            for name in ("policy.zip", "receipt.json", "assets.json"):
                (root / name).write_text("{}")
            sequential = ("evaluate-sequential", "--meng", "--output", str(root / "out"), "--evaluation-manifest")
            cases = (
                ((*sequential, str(root / "test.json")), "requires --final-test"),
                ((*sequential, str(root / "validation.json"), "--final-test"), "requires --final-test"),
                (("verify", "--final-test"), "requires --final-test"),
                ((*sequential, str(root / "validation.json"), "--checkpoint", str(root / "policy.zip")),
                 "requires --asset-lock and a --replay-receipt file"),
                ((*sequential, str(root / "validation.json"), "--checkpoint", str(root / "policy.zip"),
                  "--asset-lock", str(root / "assets.json"), "--replay-receipt", str(root / "receipt.json")),
                 "Checkpoint provenance invalid"),
            )
            for arguments, message in cases:
                with self.subTest(message=message, arguments=arguments[-2:]):
                    result = self.run_cli(*arguments)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(message, result.stderr)
                    self.assertFalse((root / "out").exists())

    def test_aggregate_seeds_writes_one_table_without_isaac(self):
        from test_sequential import AggregationTests

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for index, summary in enumerate(AggregationTests().summaries()):
                paths.append(root / f"summary-{index}.json")
                paths[-1].write_text(json.dumps(summary))
            command = [sys.executable, "-m", "drl_baseline.train", "aggregate-seeds", "--summaries",
                       *map(str, paths), "--output", str(root / "table.json")]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            table = json.loads((root / "table.json").read_text())
            self.assertEqual(table["across_seeds"]["success_coverage"]["n"], 4)
            failed = subprocess.run([*command[:-1], str(root / "second.json"), "--summaries", str(paths[0])],
                                    capture_output=True, text=True)
            self.assertEqual(failed.returncode, 2)
            self.assertIn("Cannot aggregate", failed.stderr)
