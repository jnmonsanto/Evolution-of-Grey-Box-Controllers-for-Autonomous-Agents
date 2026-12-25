"""Regression tests for device selection and missing training route candidates."""
from types import SimpleNamespace
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from drl_baseline.compute import check_cuda, check_policy, select_device
from drl_baseline.hospital_navigation import EmptySample, HospitalNavigation


class ComputeTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_device_pairing(self):
        self.assertEqual(select_device(2, "cuda"), "cuda:2")
        self.assertEqual(os.environ["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(select_device(1, "cuda:1"), "cuda:1")
        self.assertEqual(select_device(1, "cpu"), "cpu")
        for value in ("auto", "cuda:0", "cuda:-1"):
            with self.assertRaises(ValueError):
                select_device(1, value)
        os.environ["CUDA_VISIBLE_DEVICES"] = "2"
        with self.assertRaises(ValueError):
            select_device(0, "cuda")

    def test_unavailable_or_wrong_gpu(self):
        with patch("torch.cuda.is_available", return_value=False), self.assertRaises(RuntimeError):
            check_cuda("cuda:1")
        with (patch("torch.cuda.is_available", return_value=True),
              patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(uuid="a", name="card")),
              patch("subprocess.check_output", return_value="GPU-b"), self.assertRaises(RuntimeError)):
            check_cuda("cuda:1")

    def test_reject_cpu_fallback_or_split_policy(self):
        cpu = SimpleNamespace(device="cpu")
        model = SimpleNamespace(device="cpu", policy=SimpleNamespace(parameters=lambda: [cpu]))
        with self.assertRaises(RuntimeError):
            check_policy(model, "cuda:1")
        model.device = "cuda:1"
        with self.assertRaises(RuntimeError):
            check_policy(model, "cuda:1")


class DrawTests(unittest.TestCase):
    def setUp(self):
        self.nav = HospitalNavigation.__new__(HospitalNavigation)
        self.nav.mesh = Mock()
        self.nav.robot = object()
        self.nav.walk_probabilities = [1.]
        self.nav.static_overlap = Mock(return_value=False)
        self.nav.path = lambda a, b, agent: np.array([a, b])

    def test_empty_draw_consumes_attempt_and_still_checks_endpoints(self):
        draw = self.nav.mesh.query_random_point
        draw.side_effect = [None, (0,0,0), (1,0,0), (0,0,0), (4,0,0)]
        valid = Mock(return_value=True)
        with patch("builtins.print"):
            route = self.nav.robot_route("robot_train", valid)
        self.assertEqual(draw.call_count, 5)
        self.assertEqual(valid.call_count, 2)
        np.testing.assert_array_equal(route[-1], [4,0,0])

    def test_no_retry_for_tour_or_other_errors(self):
        draw = self.nav.mesh.query_random_point
        draw.return_value = None
        with self.assertRaises(EmptySample):
            self.nav.robot_route("tour", lambda _: True)
        draw.side_effect = RuntimeError("mesh invalid")
        with self.assertRaisesRegex(RuntimeError, "mesh invalid"):
            self.nav.robot_route("robot_train", lambda _: True)
        self.assertEqual(draw.call_count, 2)

    def test_persistent_empty_draws_fail(self):
        draw = self.nav.mesh.query_random_point
        draw.return_value = None
        with patch("builtins.print"), self.assertRaisesRegex(RuntimeError, "Unable to sample"):
            self.nav.robot_route("robot_train", lambda _: True)
        self.assertEqual(draw.call_count, 500)
