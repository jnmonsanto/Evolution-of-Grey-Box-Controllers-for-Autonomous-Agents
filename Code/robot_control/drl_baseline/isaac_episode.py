"""In-process, fixed-step TurtleBot 4 navigation episodes for Isaac Sim."""

from collections import deque
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .hospital_navigation import (CROWD_ROOT, EVALUATION_ROUTES, EVALUATION_SEED,
                                  HospitalNavigation, Pedestrians, crowd_settings)
from .meng_lidar import A1_PROFILE, HOKUYO_PROFILE, SCAN_HZ
from .observations import HISTORY_FRAMES, local_goal, scan_points, temporal_raster
from .route_progress import RouteProgress
from .fused_odometry import FusedOdometry, imu_quaternion, stationary_rates
from .odometry import WheelOdometry, goal_input

ROBOT = "/root/hospital/turtlebot4"
BASE = f"{ROBOT}/Geometry/base_link"
SCAN = f"{BASE}/shell_link/rplidar_link/Scan"
PHYSICS_HZ = 60
ACTION_TICKS = 6
SCAN_TICKS = PHYSICS_HZ // SCAN_HZ
WHEEL_RADIUS = 0.03575
WHEEL_SEPARATION = 0.233
LINEAR_LIMIT = 0.5
ANGULAR_LIMIT = 2.0
SETTLE_TICKS = 30


def sweep_yaw(profile, mount_yaw):
    """Return the base-frame yaw of a LiDAR profile's zero angle."""
    # Centre Meng's 270-degree Hokuyo on the robot's heading, leaving the blind
    # sector behind it. The 360-degree profile follows the authored mount.
    return 0.0 if profile == HOKUYO_PROFILE else mount_yaw


def heading_reward(relative_goal, beam_points):
    """Select the closest feasible direction on Meng's deterministic 60-heading grid."""
    target = float(np.clip(math.atan2(relative_goal[1], relative_goal[0]), -np.pi / 2, np.pi / 2))
    distances = np.linalg.norm(beam_points, axis=1)
    angles = np.arctan2(beam_points[:, 1], beam_points[:, 0])
    eligible = (distances > 0) & (distances < 5) & (abs(angles) <= np.pi / 2)
    # Keep invalid beam slots so missing returns do not shift group boundaries.
    masked = np.where(eligible, distances, np.inf)
    groups = np.pad(masked, (0, -len(masked) % 6), constant_values=np.inf).reshape(-1, 6)
    populated = np.flatnonzero(np.isfinite(groups).any(axis=1))
    obstacles = angles[6 * populated + np.argmin(groups[populated], axis=1)]
    chosen = target
    if obstacles.size:
        candidates = np.linspace(-np.pi / 2, np.pi / 2, 60, endpoint=False)
        feasible = candidates[np.all(abs(candidates[:, None] - obstacles) >= 0.2, axis=1)]
        chosen = float(feasible[np.argmin(abs(feasible - target))]) if feasible.size else np.pi / 2
    return 0.6 * (np.pi / 6 - abs(chosen - target))


def reward_outcome(previous, distance, clearance, yaw_rate, contact, timeout, heading):
    """Return the baseline reward components and Gymnasium ending flags."""
    collision = contact or clearance <= 0.3
    success = distance <= 0.3 and not collision
    deadline = timeout and not (collision or success)
    components = {
        "goal": 20.0 if success else -20.0 if deadline else 3.2 * (previous - distance),
        "obstacle": -20.0 if collision else -0.2 * max(1.2 - clearance, 0.0),
        "rotation": -min(0.2 * max(abs(yaw_rate) - 0.5, 0.0), 0.5),
        "heading": heading,
    }
    return components, collision, success, deadline


class IsaacEpisode:
    """Own the physics timeline. Instantiate only after SimulationApp startup."""

    odometry = None

    def __init__(self, scene, *, max_steps=300, test_room=False, crowd_config=None, crowd_count=None, pose_source="ground-truth"):
        if pose_source == "fused":  # Compatibility with earlier launch scripts.
            pose_source = "wheel-imu"
        if pose_source not in ("wheel-imu", "wheel", "ground-truth"):
            raise ValueError("Unknown pose source")
        self.pose_source = pose_source
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.types import ArticulationAction
        from omni.physx import get_physx_scene_query_interface, get_physx_simulation_interface
        import omni.usd
        from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Sdf, Usd, UsdGeom, UsdPhysics

        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        context = omni.usd.get_context()
        self.overlay = TemporaryDirectory(prefix="turtlebot4-episode-")
        source = Sdf.Layer.FindOrOpen(str(scene))
        layer = Sdf.Layer.CreateNew(str(Path(self.overlay.name) / "episode.usda"))
        layer.subLayerPaths = [str(scene)]
        for key in source.pseudoRoot.ListInfoKeys():
            if key not in ("subLayers", "subLayerOffsets"):
                layer.pseudoRoot.SetInfo(key, source.pseudoRoot.GetInfo(key))
        for graph in ("Drive", "State", "Camera", "Lidar"):
            Sdf.CreatePrimInLayer(layer, f"/root/TurtleBot4_{graph}").active = False
        if test_room:
            Sdf.CreatePrimInLayer(layer, "/root/hospital").referenceList.ClearEditsAndMakeExplicit()
        layer.Save()
        if not context.open_stage(layer.identifier):
            raise RuntimeError(f"Could not open {scene}")
        stage = context.get_stage()
        stage.Load()
        self.max_steps = max_steps
        self.terminal_deadline = crowd_config is not None
        self.lidar_profile = A1_PROFILE
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            cache = UsdGeom.XformCache()
            base = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(BASE))
            laser = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(SCAN))
            mount = laser * base.GetInverse()
            self.mount_xyz = np.array(mount.ExtractTranslation())
            forward = mount.TransformDir(Gf.Vec3d(1, 0, 0))
            self.mount_yaw = math.atan2(forward[1], forward[0])
            self.sweep_yaw = sweep_yaw(self.lidar_profile, self.mount_yaw)
            self.spawn = np.array(base.ExtractTranslation(), dtype=np.float32)
            rotation = base.ExtractRotationQuat()
            self.orientation = np.array((rotation.GetReal(), *rotation.GetImaginary()), dtype=np.float32)
            if test_room:
                self._make_room(stage, self.spawn)
            elif not any(
                prim.HasAPI(UsdPhysics.CollisionAPI) and not self._robot_path(str(prim.GetPath()))
                for prim in Usd.PrimRange(stage.GetPrimAtPath("/root/hospital"), Usd.TraverseInstanceProxies())
            ):
                raise RuntimeError("Hospital payload did not resolve with collision geometry")
            for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            scene_prim = stage.GetPrimAtPath("/PhysicsScene")
            PhysxSchema.PhysxSceneAPI.Apply(scene_prim).CreateEnableEnhancedDeterminismAttr(True)

        self.pedestrians = None
        self.navigation = None
        if crowd_config is not None:
            count, self.crowd_seed, spawn_areas, walk_areas = crowd_settings(crowd_config, scene)
            self.navigation = HospitalNavigation(spawn_areas, walk_areas, self._static_overlap)
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                self.pedestrians = Pedestrians(stage, self.navigation, count if crowd_count is None else crowd_count)

        self.world = World(physics_dt=1 / PHYSICS_HZ, rendering_dt=1 / PHYSICS_HZ)
        self.robot = self.world.scene.add(SingleArticulation(BASE, name="turtlebot4"))
        self.imu = None
        self.calibration = None
        if pose_source == "wheel-imu":
            from isaacsim.sensors.experimental.physics import IMU, IMUSensor
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                self.imu = IMUSensor(IMU.create(
                    BASE + "/GuidanceIMU", translations=[[0., 0., 0.]],
                    orientations=[[1., 0., 0., 0.]], linear_acceleration_filter_size=1,
                    angular_velocity_filter_size=1, orientation_filter_size=1))
        self.world.reset()
        if self.pedestrians is not None:
            from isaacsim.core.simulation_manager import SimulationManager

            self.pedestrians.bind_physics(SimulationManager.get_physics_sim_view())
        self.wheels = np.array([self.robot.get_dof_index(name) for name in
                                ("left_wheel_joint", "right_wheel_joint")])
        self.default_joints = np.array(self.robot.get_joint_positions(), copy=True)
        self.action_type = ArticulationAction
        self.query = get_physx_scene_query_interface()
        if self.navigation is not None:
            self.navigation.seed("evaluation", EVALUATION_SEED)
            # Legacy diagnostic split: regenerated at startup, same-direction exclusion only.
            self.evaluation_routes = []
            for _ in range(EVALUATION_ROUTES):
                route = self.navigation.robot_route(
                    "evaluation", self._clear_endpoint,
                    [(held[0], held[-1]) for held in self.evaluation_routes], include_reverse=False)
                self.evaluation_routes.append(route)
            # Training excludes these endpoint pairs in both directions. A loaded
            # evaluation manifest replaces them with its frozen target segments.
            self.held_out_pairs = [(route[0], route[-1]) for route in self.evaluation_routes]

        self.path_from_id = PhysicsSchemaTools.intToSdfPath
        self.contact = False
        self.contact_body = None
        self.contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(
            self._on_contact
        )
        self.history = deque(maxlen=HISTORY_FRAMES)
        self.done = True

    @staticmethod
    def _robot_path(path):
        return path == ROBOT or path.startswith(ROBOT + "/")

    @staticmethod
    def _make_room(stage, spawn):
        from pxr import Gf, UsdGeom, UsdPhysics

        ground = UsdGeom.Cube.Define(stage, "/root/TestFloor")
        ground.AddTranslateOp().Set(Gf.Vec3d(float(spawn[0]), float(spawn[1]), -0.05))
        ground.AddScaleOp().Set(Gf.Vec3f(3, 3, 0.05))
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
        wall = UsdGeom.Cube.Define(stage, "/root/TestWall")
        wall.AddTranslateOp().Set(Gf.Vec3d(float(spawn[0]) + 0.75, float(spawn[1]), 0.4))
        wall.AddScaleOp().Set(Gf.Vec3f(0.05, 1.0, 0.4))
        UsdPhysics.CollisionAPI.Apply(wall.GetPrim())

    def _static_overlap(self, centre, half_extent):
        """PhysX map query for route planning. Ignore both robot and pedestrians."""
        from carb import Float3, Float4

        occupied = False

        def hit(item):
            nonlocal occupied
            names = (str(item.rigid_body), str(item.collision))
            if not any(self._robot_path(x) or x.startswith(CROWD_ROOT + "/") for x in names):
                occupied = True
            return not occupied

        self.query.overlap_box(Float3(*map(float, half_extent)), Float3(*map(float, centre)),
                               Float4(0, 0, 0, 1), hit, False)
        return occupied

    def _clear_endpoint(self, point):
        return not self._static_overlap(np.asarray(point) + [0., 0., .23], [.32, .32, .215])

    def check_routes(self, targets):
        """Reject unsafe frozen inputs. Never silently reroute a locked evaluation."""
        from .route_clearance import clear
        for target in targets:
            if not clear(target["route"], self._static_overlap):
                raise ValueError(f"Static footprint blocked on target {target['index']}. "
                                 "Prepare a new screened manifest before evaluation.")

    def _on_contact(self, headers, contacts):
        for header in headers:
            a = self._robot_path(str(self.path_from_id(header.actor0)))
            b = self._robot_path(str(self.path_from_id(header.actor1)))
            if a != b:
                start = header.contact_data_offset
                end = start + header.num_contact_data
                # A floor support normal points vertically. Count side impacts.
                if any(abs(contacts[i].normal[2]) < 0.65 for i in range(start, end)):
                    self.contact = True
                    other = header.actor1 if a else header.actor0
                    body = str(self.path_from_id(other))
                    if self.contact_body is None or body.startswith(CROWD_ROOT + "/"):
                        self.contact_body = body

    def _drive(self, linear, angular):
        half = angular * WHEEL_SEPARATION / 2
        velocity = np.array((linear - half, linear + half)) / WHEEL_RADIUS
        self.robot.apply_action(self.action_type(joint_velocities=velocity, joint_indices=self.wheels))

    def _pose(self):
        position, quaternion = self.robot.get_world_pose()
        w, x, y, z = quaternion
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return np.array((*position, yaw))

    def _scan(self, pose=None):
        x, y, z, yaw = self._pose() if pose is None else pose
        offset_x, offset_y, offset_z = self.mount_xyz
        start = (float(x + math.cos(yaw) * offset_x - math.sin(yaw) * offset_y),
                 float(y + math.sin(yaw) * offset_x + math.cos(yaw) * offset_y),
                 float(z + offset_z))
        rays, angle_min, increment, near, far = self.lidar_profile
        angles = angle_min + np.arange(rays) * increment
        ranges = np.full(rays, np.inf)
        self.crowd_beams = 0
        for i, angle in enumerate(angles + yaw + self.sweep_yaw):
            closest = math.inf
            crowd_hit = False

            def hit(item):
                nonlocal closest, crowd_hit
                body = str(item.rigid_body)
                shape = str(item.collision)
                if item.distance < closest and not (self._robot_path(body) or self._robot_path(shape)):
                    closest = item.distance
                    crowd_hit = body.startswith(CROWD_ROOT + "/") or shape.startswith(CROWD_ROOT + "/")
                return True

            self.query.raycast_all(start, (math.cos(angle), math.sin(angle), 0.0), far, hit)
            ranges[i] = closest
            self.crowd_beams += int(crowd_hit and near <= closest <= far)
        sensor_pose = (*self.mount_xyz[:2], self.sweep_yaw)
        valid = (ranges > 0) & (ranges <= far)
        raw_points = scan_points(ranges, angle_min, increment, 0.0, far, sensor_pose)
        scan_clearance = float(np.min(np.linalg.norm(raw_points, axis=1), initial=np.inf))
        if np.any(ranges == 0):
            scan_clearance = min(scan_clearance, math.hypot(offset_x, offset_y))
        self.clearance = scan_clearance

        measured = valid & (ranges >= near)
        points = raw_points[measured[valid]]
        self.heading_beams = np.full((rays, 2), np.nan)
        self.heading_beams[measured] = points
        self.history.append((self.ticks / PHYSICS_HZ, points))

    def _update_fusion(self):
        self.odometry.update(self._wheel_angles(), self.imu.get_sensor_reading())

    def _wheel_angles(self):
        return self.robot.get_joint_positions()[self.wheels]

    def _guidance(self, truth):
        if self.odometry is not None:
            return self.odometry.pose.copy()
        return np.array([truth[0], truth[1], truth[3]])

    def _observation(self, guidance):
        return {"lidar": temporal_raster(self.history),
                "goal": goal_input(guidance, self.sub_goal)}

    @property
    def sub_goal(self):
        progress = getattr(self, "route_progress", None)
        if progress is not None:
            return progress.sub_goal
        return self.route[self.waypoint, :2]

    def _advance_waypoint(self, pose):
        progress = getattr(self, "route_progress", None)
        if progress is not None:
            # NavMesh routes: monotonic arc-length progress with the protocol lookahead.
            progress.update(pose[:2])
            return
        # Static fixture: its two-point route keeps the historical 0.3 m capture.
        while self.waypoint < len(self.route) - 1 and np.linalg.norm(pose[:2] - self.sub_goal) <= 0.3:
            self.waypoint += 1

    def _use_route(self, route):
        self.route = np.asarray(route)
        self.waypoint = 1
        self.route_progress = RouteProgress(self.route) if self.navigation is not None else None
        self.goal = self.route[-1, :2]

    def reset(self, *, seed=None, goal_offset=None, route=None, crowd_seed=None):
        rng = np.random.default_rng(seed)
        position, orientation = self.spawn, self.orientation
        if self.navigation is not None:
            if route is None:
                self.navigation.seed("robot_train", rng.integers(2**31 - 1))
                route = self.navigation.robot_route("robot_train", self._clear_endpoint, self.held_out_pairs)
            position = np.array(route[0], dtype=np.float32)
            position[2] += self.spawn[2]
            delta = route[1, :2] - route[0, :2]
            half_yaw = math.atan2(delta[1], delta[0]) / 2
            orientation = np.array((math.cos(half_yaw), 0, 0, math.sin(half_yaw)))
            self.pedestrians.reset(self.crowd_seed if crowd_seed is None else crowd_seed, position)
        else:
            offset = np.asarray(goal_offset if goal_offset is not None else (1.5, rng.uniform(-0.2, 0.2)))
            if offset.shape != (2,) or not np.isfinite(offset).all():
                raise ValueError("goal_offset must be a finite planar vector")
            route = np.array([self.spawn, self.spawn + (*offset, 0)])
        self._use_route(route)
        return self._settle(position, orientation)

    def _calibrate(self):
        # The crowd is frozen and the drive is stopped. No episode time elapses.
        rows = []
        for tick in range(10 * PHYSICS_HZ + 1):
            if tick:
                self.world.step(render=False)
            reading = self.imu.get_sensor_reading()
            rows.append([reading.time, *imu_quaternion(reading), *self._wheel_angles()])
        return stationary_rates(rows, 1 / PHYSICS_HZ)

    def _settle(self, position, orientation):
        """Place the robot at rest, settle 30 ticks with a static crowd, take one scan."""
        self._drive(0, 0)
        self.robot.set_world_pose(position, orientation)
        self.robot.set_linear_velocity(np.zeros(3))
        self.robot.set_angular_velocity(np.zeros(3))
        self.robot.set_joint_positions(self.default_joints)
        self.robot.set_joint_velocities(np.zeros_like(self.default_joints))
        for _ in range(SETTLE_TICKS):
            self.world.step(render=False)
        if self.imu is not None and self.calibration is None:
            self.calibration = self._calibrate()
            # Repeat normal placement after calibration, including the first reset.
            return self._settle(position, orientation)
        self.ticks = self.steps = 0
        self.history.clear()
        self.clearance = math.inf
        self.contact = self.done = False
        self.contact_body = None
        # Align once at the commanded spawn, never re-anchor at a target switch.
        self.odometry = None
        if self.pose_source != "ground-truth":
            initial = (position, orientation, self._wheel_angles(), WHEEL_RADIUS, WHEEL_SEPARATION)
            if self.pose_source == "wheel-imu":
                self.odometry = FusedOdometry(*initial, 1 / PHYSICS_HZ,
                                              initial_imu=self.imu.get_sensor_reading(),
                                              calibration=self.calibration)
            else:
                self.odometry = WheelOdometry(*initial)
        pose = self._pose()
        guidance = self._guidance(pose)
        if self.route_progress is not None:
            self.route_progress.update(guidance[:2])
        self.distance = float(np.linalg.norm(pose[:2] - self.goal))
        self._scan()
        return self._observation(guidance), {"goal_world_xy": self.goal.copy(), "pose": pose, "guidance_xyyaw": guidance,
                                         "time_s": self.ticks / PHYSICS_HZ}

    def start_round(self, robot_start, crowd_state, continuation_seed, route, continuations=None):
        """Restore a frozen round state exactly, then apply the reset warm-up."""
        if self.navigation is None:
            raise RuntimeError("Sequential rounds need the populated navigation backend")
        self.pedestrians.restore(crowd_state, continuation_seed, continuations)
        self._use_route(route)
        return self._settle(np.array(robot_start["position"], dtype=np.float32),
                            np.array(robot_start["orientation_wxyz"], dtype=float))

    def set_target(self, route):
        """Advance in place: keep robot, crowd, clock and LiDAR history; restart the target timer."""
        if self.navigation is None:
            raise RuntimeError("Sequential targets need the populated navigation backend")
        self._use_route(route)
        self.steps = 0
        self.done = False
        pose = self._pose()
        guidance = self._guidance(pose)
        self.route_progress.update(guidance[:2])
        # Re-initialize the Eq. 2 potential so a target switch adds no progress reward.
        self.distance = float(np.linalg.norm(pose[:2] - self.goal))
        return self._observation(guidance), {"goal_world_xy": self.goal.copy(), "pose": pose, "guidance_xyyaw": guidance,
                                         "time_s": self.ticks / PHYSICS_HZ}

    def crowd_state(self):
        """One row per pedestrian: x, y, z and next-waypoint index, for replay digests."""
        crowd = self.pedestrians
        if crowd is None or not len(crowd.positions):
            return np.zeros((0, 4))
        return np.column_stack((crowd.positions, crowd.waypoints))

    def round_start(self, route):
        """Return the robot start pose used by reset for a NavMesh route."""
        position = np.array(route[0], dtype=np.float32)
        position[2] += self.spawn[2]
        delta = np.asarray(route[1][:2]) - np.asarray(route[0][:2])
        half_yaw = math.atan2(delta[1], delta[0]) / 2
        return {"position": position.tolist(),
                "orientation_wxyz": [math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)]}

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before stepping an ended episode")
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all() or np.any(abs(action) > 1):
            raise ValueError("Expected two finite normalized actions in [-1, 1]")
        linear = LINEAR_LIMIT * (1 + action[0]) / 2
        angular = ANGULAR_LIMIT * action[1]
        self.contact = False
        self.contact_body = None
        # Retain clearance and heading beams until the next real sweep.
        self._drive(linear, angular)
        for _ in range(ACTION_TICKS):
            if self.pedestrians is not None:
                self.pedestrians.step(1 / PHYSICS_HZ)
            self.world.step(render=False)
            if isinstance(self.odometry, FusedOdometry):
                self._update_fusion()
            elif self.odometry is not None:
                self.odometry.update(self._wheel_angles())
            self.ticks += 1
            if self.ticks % SCAN_TICKS == 0:
                self._scan()
        self.steps += 1
        pose = self._pose()
        distance = float(np.linalg.norm(pose[:2] - self.goal))
        guidance = self._guidance(pose)
        self._advance_waypoint(guidance)
        parts, collision, success, deadline = reward_outcome(
            self.distance, distance, self.clearance, angular, self.contact, self.steps >= self.max_steps,
            heading_reward(local_goal((pose[0], pose[1], pose[3]), self.sub_goal), self.heading_beams),
        )
        self.distance = distance
        # The Meng deadline is part of the task. Retain the historical fixture's
        # time-limit truncation for its legacy policy and diagnostics.
        terminated = collision or success or (deadline and self.terminal_deadline)
        truncated = deadline and not self.terminal_deadline
        self.done = terminated or truncated
        if self.done:
            self._drive(0, 0)
        info = {"pose": pose, "guidance_xyyaw": guidance, "time_s": self.ticks / PHYSICS_HZ, "collision": collision,
                "contact": self.contact, "contact_body": self.contact_body, "is_success": success,
                "timeout": deadline, "reward_components": parts,
                "clearance_m": self.clearance, "history_scans": len(self.history),
                "scan_time_s": self.history[-1][0]}
        if isinstance(self.odometry, FusedOdometry):
            info["fusion"] = self.odometry.diagnostics.copy()
        return self._observation(guidance), sum(parts.values()), terminated, truncated, info

    def close(self):
        self._drive(0, 0)
        self.contact_subscription = None
        if self.imu is not None:
            self.imu.reset()
        self.world.stop()
        self.world.clear_instance()
        self.overlay.cleanup()
