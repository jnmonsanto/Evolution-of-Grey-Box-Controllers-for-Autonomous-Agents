"""Protect the asset- and split-specific evaluation preflight."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from drl_baseline.evaluation_manifest import environment_mismatches
from drl_baseline.train import freeze_tour
from test_sequential import fixture


# Use small artificial tours and a fake resolver to isolate input identity from Isaac hardware.
class AssetSplitTests(unittest.TestCase):
    def test_asset_lock_is_part_of_manifest_compatibility(self):
        manifest = fixture()
        manifest["environment"]["asset_lock_sha256"] = "lock-a"
        self.assertEqual(environment_mismatches(manifest, {
            **manifest["environment"], "asset_lock_sha256": "lock-b",
        }), ["asset_lock_sha256"])

    def test_copy_cannot_reintroduce_an_excluded_route(self):
        tour = fixture()
        with TemporaryDirectory() as directory:
            output = Path(directory) / "overlap.json"
            args = SimpleNamespace(tour_template=tour, excluded_tours=[tour], output=output)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                freeze_tour(SimpleNamespace(), args, tour["environment"])
            self.assertFalse(output.exists())

    def test_current_set_of_usd_dependencies_is_hashed_with_relative_names(self):
        import hashlib
        import sys

        from drl_baseline.usd_assets import fingerprint

        with TemporaryDirectory() as directory:
            scene = Path(directory) / "scene.usda"
            scene.write_bytes(b"scene")
            external = "https://example.invalid/path/mesh.usd"
            resolver = SimpleNamespace(Resolve=lambda path: path,
                                       OpenAsset=lambda path: SimpleNamespace(GetBuffer=lambda: b"mesh"))
            pxr = SimpleNamespace(Ar=SimpleNamespace(GetResolver=lambda: resolver),
                                  Sdf=SimpleNamespace(AssetPath=str),
                                  UsdUtils=SimpleNamespace(ComputeAllDependencies=lambda _: ([], [external], [])))
            with patch.dict(sys.modules, pxr=pxr):
                lock = fingerprint(scene)
                self.assertEqual([row["uri"] for row in lock["assets"]], [external, "scene.usda"])
                self.assertEqual(lock["assets"][0]["sha256"], hashlib.sha256(b"mesh").hexdigest())
                pxr.UsdUtils.ComputeAllDependencies = lambda _: ([], [], ["missing.usd"])
                with self.assertRaisesRegex(RuntimeError, "missing.usd"):
                    fingerprint(scene)

    def test_compressed_manifest_round_trips_without_overwrite(self):
        from drl_baseline.evaluation_manifest import ManifestError, load, write

        doc = fixture()
        with TemporaryDirectory() as directory:
            output = Path(directory) / "manifest.json.gz"
            write(output, doc)
            self.assertEqual(load(output), doc)
            with self.assertRaises(ManifestError):
                write(output, doc)

    # Frozen continuations must supply the next waypoint even when a live NavMesh is unavailable.
    def test_frozen_crowd_advances_without_a_navmesh_query(self):
        import numpy as np

        from drl_baseline.hospital_navigation import Pedestrians

        crowd = Pedestrians.__new__(Pedestrians)
        crowd.positions = np.array([[0.0, 0.0, 0.0]])
        crowd.navigation = SimpleNamespace(seed=lambda *_: None)
        crowd._write_transforms = lambda **_: None
        crowd._path = lambda _: self.fail("A frozen replay must not ask the NavMesh for a path")
        state = {"positions": [[0, 0, 0]], "speeds": [1], "waypoints": [1],
                 "paths": [[[0, 0, 0], [1, 0, 0]]]}
        paths = [[[[1, 0, 0], [1, 1, 0]]]]
        crowd.restore(state, 1, paths)
        crowd.step(1.5)
        np.testing.assert_array_equal(crowd.positions, [[1.0, 0.5, 0.0]])
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            crowd.step(0.6)
