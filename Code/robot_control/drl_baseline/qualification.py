"""Verification-only checks for the populated hospital."""

import json
import math

import numpy as np

from .evaluation_manifest import PROTOCOL, TARGET_DEADLINE_ACTIONS
from .hospital_navigation import path_length


# Each invocation isolates one condition. The 1,200-action deadline here differs from the five-action
# startup smoke test in verify_meng().
def qualify(backend, check):
    backend.max_steps = TARGET_DEADLINE_ACTIONS
    if check == "direction":
        return verify_direction(backend)
    if check == "routes":
        outcomes = []
        # Try short routes first and return after the first success. This is a feasibility probe, so
        # it cannot estimate an arrival rate.
        routes = sorted(enumerate(backend.evaluation_routes, 1), key=lambda row: path_length(row[1]))
        for index, route in routes:
            observation, _ = backend.reset(route=route)
            for _ in range(backend.max_steps):
                x, y = observation["goal"]
                heading = math.atan2(y, x)
                observation, _, ended, truncated, info = backend.step([
                    0.6 if abs(heading) < 0.3 else -1.0,
                    float(np.clip(heading, -1, 1)),
                ])
                if ended or truncated:
                    break
            outcomes.append({"route": index, "success": info["is_success"],
                             "collision": info["collision"], "sim_seconds": info["time_s"]})
            print(json.dumps({"route_check": outcomes[-1]}), flush=True)
            if info["is_success"]:
                return
        raise AssertionError(f"No held-out route traversed: {outcomes}")

    _, entry = backend.reset(seed=10)
    crowd = backend.pedestrians
    # Hold the crowd still to isolate the deliberate contact and timeout probes.
    crowd.speeds[:] = 0
    if check == "contact":
        x, y, z, yaw = entry["pose"]
        # Place one known collider in the chassis path. A proximity-only ending would fail the
        # contact assertion.
        crowd.positions[0] = (x + 0.33 * math.cos(yaw), y + 0.33 * math.sin(yaw), z)
        crowd._write_transforms(reset=True)
        _, _, ended, truncated, info = backend.step([-1, 0])
        assert ended and not truncated and info["collision"] and info["contact"], info
        assert info["contact_body"].startswith(crowd.names[0]), info
        print(json.dumps({"pedestrian_contact": info["contact_body"], "terminated": ended}), flush=True)
    else:
        # A zero-speed request removes intentional motion. The last action should end the task with
        # a −20 goal component.
        for index in range(1, backend.max_steps + 1):
            _, _, ended, truncated, info = backend.step([-1, 0])
            assert not truncated and ended == (index == backend.max_steps) and info["timeout"] == ended, (index, info)
        assert info["time_s"] == index * PROTOCOL["action_period_s"] and info["reward_components"]["goal"] == -20, info
        print(json.dumps({"timeout": info["timeout"], "terminated": ended, "truncated": truncated,
                          "actions": index, "sim_seconds": info["time_s"]}), flush=True)


def verify_direction(backend):
    backend.reset(seed=10)
    original_query = backend.query

    # Wrap the real query and forward every hit unchanged. Count a pedestrian only when its collider
    # wins the nearest non-robot return.
    class ProbeQuery:
        def __init__(self, path):
            self.path = path
            self.angles = []
            self.origins = []
            self.target_returns = 0

        def raycast_all(self, origin, direction, limit, callback):
            self.angles.append(math.atan2(direction[1], direction[0]))
            self.origins.append(origin)
            nearest = (math.inf, "")

            def observe(item):
                nonlocal nearest
                shape, body = str(item.collision), str(item.rigid_body)
                if item.distance < nearest[0] and not any(map(backend._robot_path, (shape, body))):
                    nearest = (item.distance, self.path if self.path in (shape, body) else "")
                return callback(item)

            original_query.raycast_all(origin, direction, limit, observe)
            if nearest[1] == self.path and backend.lidar_profile[3] <= nearest[0] <= limit:
                self.target_returns += 1

    def scan(sensor, yaw, target):
        probe = ProbeQuery(target)
        backend.query = probe
        x, y, z = backend.mount_xyz
        cosine, sine = math.cos(yaw), math.sin(yaw)
        try:
            # Invert the mount transform to keep the scanner origin fixed in world coordinates as
            # the synthetic chassis yaw changes.
            backend._scan((sensor[0] - x*cosine + y*sine, sensor[1] - x*sine - y*cosine,
                           sensor[2] - z, yaw))
        finally:
            backend.query = original_query
        angles = np.arctan2(np.sin(np.array(probe.angles) - yaw), np.cos(np.array(probe.angles) - yaw))
        np.testing.assert_allclose(np.sort(np.mod(np.degrees(angles) + 0.5, 360)), np.arange(360) + 0.5, atol=1e-5, rtol=0)
        np.testing.assert_allclose(probe.origins, np.tile(sensor, (360, 1)), atol=1e-8)
        return probe.target_returns

    for (x, y, z), target in zip(backend.pedestrians.positions, backend.pedestrians.names):
        # This angular coverage probe sits 35 cm above the path. It cannot establish visibility at
        # the ordinary mounted scan height.
        origin = (x - 0.85, y, z + 0.35)
        visible = scan(origin, math.pi / 3, target)
        if visible:
            rear = scan(origin, math.pi, target)
            assert rear > 0, rear
            print(json.dumps({"mount_yaw_deg": math.degrees(backend.mount_yaw),
                              "field_deg": 360, "rays": 360,
                              "front_right_returns": visible, "directly_behind_returns": rear,
                              "target": target}), flush=True)
            return
    raise AssertionError("No unobstructed front-right pedestrian probe position")
