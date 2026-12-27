"""In-process, fixed-step TurtleBot 4 navigation episodes for Isaac Sim."""

from collections import deque
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .evaluation_manifest import inside_goal_radius
from .floor_contacts import FLOOR_MESHES, FloorSupport
from .hospital_navigation import (CROWD_ROOT, EVALUATION_ROUTES, EVALUATION_SEED,
                                  HospitalNavigation, Pedestrians, crowd_settings)
from .meng_lidar import A1_PROFILE, HOKUYO_PROFILE, SCAN_HZ
from .navigation_reward import (ACTION_TICKS, ANGULAR_LIMIT, LINEAR_LIMIT, PHYSICS_HZ,
                                NavigationReward, snapshot)
from .observations import HISTORY_FRAMES, local_goal, scan_points, temporal_raster
from .route_progress import RouteProgress
from .fused_odometry import FusedOdometry, imu_quaternion, stationary_rates
from .odometry import WheelOdometry, goal_input

# Trace a single decision from step() to _drive(), the six physics advances, _scan() and
# _observation(). Reset and linked target changes differ in which state survives.
ROBOT = "/root/hospital/turtlebot4"
BASE = f"{ROBOT}/Geometry/base_link"
SCAN = f"{BASE}/shell_link/rplidar_link/Scan"
# The action and scan periods coincide for the current A1 profile. Tick counters use simulation time
# throughout.
SCAN_TICKS = PHYSICS_HZ // SCAN_HZ
WHEEL_RADIUS = 0.03575  # Metres from axle to tread.
WHEEL_SEPARATION = 0.233  # Metres between left and right wheel centres.
SETTLE_TICKS = 30  # Half a simulated second, outside the episode clock.
# Meng Eq. 8 with N = 60. Centre the integer indices so opposing bearings are exact negatives.
HEADING_COUNT = 60
HEADING_GRID = (np.arange(HEADING_COUNT) - HEADING_COUNT // 2) * (math.pi / HEADING_COUNT)
HEADING_GRID.setflags(write=False)


def sweep_yaw(profile, mount_yaw):
    """Return the base-frame yaw of a LiDAR profile's zero angle."""
    # Centre Meng's 270-degree Hokuyo on the robot's heading, leaving the blind
    # sector behind it. The 360-degree profile follows the authored mount.
    return 0.0 if profile == HOKUYO_PROFILE else mount_yaw


def _select_heading(target, obstacles, candidates):
    """Select the closest grid heading satisfying Meng Eq. 9 for every return."""
    # Both bearings are in [−π/2, π/2]. The absolute difference is already the
    # shortest angular separation. Eq. 9 allows exactly 0.2 rad on either side.
    gaps = np.abs(candidates[:, None] - obstacles)
    feasible = candidates[np.all(gaps >= 0.2, axis=1)]
    if not feasible.size:
        return math.pi / 2
    # Algorithm 1, line 10 replaces the incumbent on equality, so the last closest candidate wins.
    reverse = feasible[::-1]
    return float(reverse[np.argmin(abs(reverse - target))])


def _nearest_heading_bearings(beam_points):
    """Keep the closest eligible base-frame return in each six-beam group (Meng, p. 5)."""
    ranges = np.linalg.norm(beam_points, axis=1)
    bearings = np.arctan2(beam_points[:, 1], beam_points[:, 0])
    valid = (ranges > 0) & (ranges < 5) & (abs(bearings) <= math.pi / 2)
    # Mask misses in place so they never shift group boundaries. A short last group still counts.
    ranges[~valid] = np.inf
    if len(ranges) % 6:
        ranges = np.pad(ranges, (0, -len(ranges) % 6), constant_values=np.inf)
    groups = ranges.reshape(-1, 6)
    rows = np.flatnonzero(np.isfinite(groups).any(axis=1))
    # The first original slot wins a distance tie. Empty groups contribute no bearing.
    return bearings[6 * rows + np.argmin(groups[rows], axis=1)]


def heading_reward(relative_goal, beam_points):
    """Score the post-action sub-goal using Meng Eqs. 5, 6, 8 and 9."""
    target = float(np.clip(math.atan2(relative_goal[1], relative_goal[0]), -math.pi / 2, math.pi / 2))
    obstacles = _nearest_heading_bearings(beam_points)
    if not obstacles.size:
        return 0.6 * (math.pi / 6)
    chosen = _select_heading(target, obstacles, HEADING_GRID)
    return 0.6 * (math.pi / 6 - abs(chosen - target))


def reward_outcome(previous, distance, clearance, yaw_rate, contact, timeout, heading):
    """Four reference terms and ending flags, before the hospital adaptation."""
    # Thesis §4.6.1 resolves simultaneous endings in this order. A collision still receives ordinary
    # progress, never a success bonus or an extra timeout penalty.
    # Keep the original range term available for reference replay. NavigationReward
    # replaces it on any qualifying contact, including a hit below the scan plane.
    clearance_breach = clearance <= 0.3
    collision = contact or clearance_breach
    success = inside_goal_radius(distance) and not collision
    deadline = timeout and not (collision or success)
    # Only the goal component switches to ±20 on arrival or expiry. Obstacle, turning and heading
    # terms still contribute on the final action.
    components = {
        "goal": 20.0 if success else -20.0 if deadline else 3.2 * (previous - distance),
        "obstacle": -20.0 if clearance_breach else -0.2 * max(1.2 - clearance, 0.0),
        # Meng Eq. 4 tests signed yaw before applying the magnitude-based penalty.
        "rotation": max(-0.2 * (abs(yaw_rate) - 0.5), -0.5) if yaw_rate > 0.5 else 0.0,
        "heading": heading,
    }
    return components, collision, success, deadline


class IsaacEpisode:
    """Own the physics timeline. Instantiate only after SimulationApp startup."""

    odometry = None
    ros_odom = None
    reward_progress = None
    _reset_scans = HISTORY_FRAMES
    _check_floor_seams = True
    _floor_supports = None
    _heading_reward = staticmethod(heading_reward)
    _reward_outcome = staticmethod(reward_outcome)
    _adapt_navigation_reward = True
    _reward = None

    def __init__(self, scene, *, max_steps=300, test_room=False, crowd_config=None, crowd_count=None, pose_source="ground-truth"):
        if pose_source == "fused":  # Compatibility with earlier launch scripts.
            pose_source = "wheel-imu"
        if pose_source not in ("ros-odom", "wheel-imu", "wheel", "ground-truth"):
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
        # Leave the native State publisher active only for ROS guidance. Drive,
        # camera and LiDAR graphs must never compete with the direct physics loop.
        self.overlay = TemporaryDirectory(prefix="turtlebot4-episode-")
        source = Sdf.Layer.FindOrOpen(str(scene))
        layer = Sdf.Layer.CreateNew(str(Path(self.overlay.name) / "episode.usda"))
        layer.subLayerPaths = [str(scene)]
        for key in source.pseudoRoot.ListInfoKeys():
            if key not in ("subLayers", "subLayerOffsets"):
                layer.pseudoRoot.SetInfo(key, source.pseudoRoot.GetInfo(key))
        for graph in ("Drive", "State", "Camera", "Lidar"):
            if graph == "State" and pose_source == "ros-odom":
                continue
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
            # USD composes row transforms in this order. Express the authored sensor origin and
            # forward axis relative to the chassis once, before the robot moves.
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
            if self._check_floor_seams and not test_room:
                self._floor_supports = {
                    path: support for path in FLOOR_MESHES
                    if (support := FloorSupport.from_stage(stage, cache, path)) is not None
                }
            # Request reports on every rigid robot link so a bumper impact can end the action even
            # if the scanner looks over the obstacle.
            for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            scene_prim = stage.GetPrimAtPath("/PhysicsScene")
            PhysxSchema.PhysxSceneAPI.Apply(scene_prim).CreateEnableEnhancedDeterminismAttr(True)

        # Supplying the crowd configuration selects the NavMesh task even for a density of zero. The
        # static fixture has a different deadline contract.
        self.pedestrians = None
        self.navigation = None
        if crowd_config is not None:
            count, self.crowd_seed, spawn_areas, walk_areas = crowd_settings(crowd_config, scene)
            self.navigation = HospitalNavigation(spawn_areas, walk_areas, self._static_overlap)
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                self.pedestrians = Pedestrians(stage, self.navigation, count if crowd_count is None else crowd_count)

        # Manual stepping holds the world still between decisions, including while PPO optimises.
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
        # Resolve joint indices by name. The two entries used below are always left, then right.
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
            # The full trainer adds both formal splits to these diagnostic exclusions.
            # The recorded example sets its own exclusion list for the saved panel.
            self.held_out_pairs = [(route[0], route[-1]) for route in self.evaluation_routes]

        self.path_from_id = PhysicsSchemaTools.intToSdfPath
        self.contact = False
        self.contact_body = None
        # Keep the subscription alive for the lifetime of the scene. The callback accumulates
        # evidence across all ticks of one command.
        self.contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(
            self._on_contact
        )
        self.history = deque(maxlen=HISTORY_FRAMES)
        self.done = True
        if pose_source == "ros-odom":
            from .ros_odometry import RosOdometry
            self.ros_odom = RosOdometry(self.spawn, self.orientation, PHYSICS_HZ)

    @staticmethod
    def _robot_path(path):
        return path == ROBOT or path.startswith(ROBOT + "/")

    @staticmethod
    def _make_room(stage, spawn):
        from pxr import Gf, UsdGeom, UsdPhysics

        # This small fixture isolates wheel motion and contact handling from hospital assets and
        # pedestrian paths.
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
            # A shape and its owning body may have different paths. Exclude both moving actors from
            # the static route check.
            names = (str(item.rigid_body), str(item.collision))
            if not any(self._robot_path(x) or x.startswith(CROWD_ROOT + "/") for x in names):
                occupied = True
            return not occupied

        self.query.overlap_box(Float3(*map(float, half_extent)), Float3(*map(float, centre)),
                               Float4(0, 0, 0, 1), hit, False)
        return occupied

    def _clear_endpoint(self, point):
        # Half-extents in metres give a 64 cm square footprint spanning 1.5–44.5 cm above the route
        # surface.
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
            # Exactly one body must belong to this robot. Ignore self-contact and unrelated scene
            # collisions.
            if a != b:
                start = header.contact_data_offset
                end = start + header.num_contact_data
                for i in range(start, end):
                    point = contacts[i]
                    if not abs(point.normal[2]) < 0.65:
                        continue
                    body = str(self.path_from_id(header.actor1 if a else header.actor0))
                    # A wheel can generate a lateral normal at a coplanar triangle seam.
                    # Check the specific collider and point. Never discard an entire header.
                    support = self._floor_supports.get(body) if self._floor_supports else None
                    if (support is not None
                            and str(self.path_from_id(header.collider1 if a else header.collider0)) == body
                            and support.supports(point.position)):
                        continue
                    self.contact = True
                    # Keep a pedestrian identifier in preference to a simultaneous static hit.
                    if self.contact_body is None or body.startswith(CROWD_ROOT + "/"):
                        self.contact_body = body
                    break

    def _drive(self, linear, angular):
        # A positive yaw makes the right wheel faster. Convert tangential m/s to joint rad/s using
        # the wheel radius.
        half = angular * WHEEL_SEPARATION / 2
        velocity = np.array((linear - half, linear + half)) / WHEEL_RADIUS
        self.robot.apply_action(self.action_type(joint_velocities=velocity, joint_indices=self.wheels))

    def _pose(self):
        position, quaternion = self.robot.get_world_pose()
        # Isaac supplies the scalar first. Keep z for the scanner but use yaw for planar guidance.
        w, x, y, z = quaternion
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return np.array((*position, yaw))

    def _scan(self, pose=None):
        x, y, z, yaw = self._pose() if pose is None else pose
        offset_x, offset_y, offset_z = self.mount_xyz
        # Rotate the fixed horizontal mount offset with the chassis. The horizontal query models an
        # instantaneous sweep with no rolling distortion or optical effects.
        start = (float(x + math.cos(yaw) * offset_x - math.sin(yaw) * offset_y),
                 float(y + math.sin(yaw) * offset_x + math.cos(yaw) * offset_y),
                 float(z + offset_z))
        rays, angle_min, increment, near, far = self.lidar_profile
        angles = angle_min + np.arange(rays) * increment
        ranges = np.full(rays, np.inf)
        self.crowd_beams = 0
        visible = set()
        # Cast in world coordinates. Retain the original beam order for the later robot-frame
        # projection.
        for i, angle in enumerate(angles + yaw + self.sweep_yaw):
            closest = math.inf
            person = None

            def hit(item):
                nonlocal closest, person
                body = str(item.rigid_body)
                shape = str(item.collision)
                # PhysX may report several shapes in any order. Keep the nearest non-robot shape and
                # its identity together.
                if item.distance < closest and not (self._robot_path(body) or self._robot_path(shape)):
                    closest = item.distance
                    person = next((path for path in (body, shape) if path.startswith(CROWD_ROOT + "/")), None)
                return True

            self.query.raycast_all(start, (math.cos(angle), math.sin(angle), 0.0), far, hit)
            ranges[i] = closest
            if person is not None and near <= closest <= far:
                self.crowd_beams += 1
                visible.add("/".join(person.split("/")[:3]))
        # An occluding wall wins over a person on the same ray. Only this sweep
        # supplies identities to the reward. The five-scan raster stays anonymous.
        self._visible_people = sorted(self.pedestrians.names.index(path) for path in visible)
        # The same sweep has two consumers. Clearance uses even near-blind-zone hits. Policy and
        # heading use only valid returns in the instrument's nominal range.
        sensor_pose = (*self.mount_xyz[:2], self.sweep_yaw)
        valid = (ranges > 0) & (ranges <= far)
        raw_points = scan_points(ranges, angle_min, increment, 0.0, far, sensor_pose)
        scan_clearance = float(np.min(np.linalg.norm(raw_points, axis=1), initial=np.inf))
        # A hit at the ray origin drops out of polar projection. Its base-frame distance is the
        # horizontal offset of the scanner.
        if np.any(ranges == 0):
            scan_clearance = min(scan_clearance, math.hypot(offset_x, offset_y))
        self.clearance = scan_clearance

        measured = valid & (ranges >= near)
        # raw_points already omits misses. Restrict the measured mask to that compact indexing
        # before slicing.
        points = raw_points[measured[valid]]
        # Keep the original six-beam groups for heading. Only the raster uses compact points.
        self.heading_beams = np.full((rays, 2), np.nan)
        self.heading_beams[measured] = points
        self.history.append((self.ticks / PHYSICS_HZ, points))

    def _update_fusion(self):
        self.odometry.update(self._wheel_angles(), self.imu.get_sensor_reading())

    def _wheel_angles(self):
        return self.robot.get_joint_positions()[self.wheels]

    # Route projection and the policy's sub-goal use this pose. In ROS mode the
    # truth argument belongs only to the caller's independent scoring path.
    def _guidance(self, truth):
        if getattr(self, "pose_source", None) == "ros-odom":
            if self.ros_odom is None:
                raise RuntimeError("ROS guidance requires the native odometry subscriber")
            # The graph clock counts physics ticks across resets. The episode
            # counter returns to zero and cannot identify an incoming ROS sample.
            return self.ros_odom.read(self.world.current_time_step_index)
        if self.odometry is not None:
            return self.odometry.pose.copy()
        return np.array([truth[0], truth[1], truth[3]])

    def _observation(self, guidance):
        if self.ticks < 0:
            raise RuntimeError("Cannot request a policy observation while settling")
        # A deque's capacity alone cannot rule out partial, stale or duplicated sweeps.
        # Only the historical replay subclass starts with a shorter window.
        expected = min(HISTORY_FRAMES, self._reset_scans + self.ticks // SCAN_TICKS)
        if len(self.history) != expected or any(
            stamp != (self.ticks - age * SCAN_TICKS) / PHYSICS_HZ
            for age, (stamp, _) in enumerate(reversed(self.history))
        ):
            raise RuntimeError(f"Expected {expected} consecutive LiDAR scans ending at tick {self.ticks}")
        # Keep world pose, pedestrian identities and termination measurements outside the network
        # inputs.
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
        # A separate projection for the heading reward prevents a topic error
        # from changing the score assigned to an identical physical trajectory.
        self.reward_progress = (RouteProgress(self.route) if self.ros_odom is not None
                                and self.navigation is not None else None)
        # The terminal target stays fixed even as the shorter lookahead point moves along the
        # polyline.
        self.goal = self.route[-1, :2]

    def reset(self, *, seed=None, goal_offset=None, route=None, crowd_seed=None):
        rng = np.random.default_rng(seed)
        position, orientation = self.spawn, self.orientation
        if self.navigation is not None:
            if route is None:
                # Draw robot and crowd plans from separate random streams. A recorded route also
                # lets a caller skip sampling entirely.
                self.navigation.seed("robot_train", rng.integers(2**31 - 1))
                route = self.navigation.robot_route("robot_train", self._clear_endpoint, self.held_out_pairs)
            position = np.array(route[0], dtype=np.float32)
            # A route vertex is on the walking surface. Lift the chassis origin to its authored
            # height.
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
        """Collect the initial LiDAR window during the static-crowd settling period."""
        self._drive(0, 0)
        # Clear articulation state as well as root velocity. Reusing the last wheel speeds would
        # leak motion into the next initial observation.
        self.robot.set_world_pose(position, orientation)
        self.robot.set_linear_velocity(np.zeros(3))
        self.robot.set_angular_velocity(np.zeros(3))
        self.robot.set_joint_positions(self.default_joints)
        self.robot.set_joint_velocities(np.zeros_like(self.default_joints))
        self.history.clear()
        # Time zero is the final settling tick. At 60 Hz the five real sweeps
        # land on ticks 6, 12, 18, 24 and 30, before any policy action.
        first_scan = -(self._reset_scans - 1) * SCAN_TICKS
        for elapsed in range(1, SETTLE_TICKS + 1):
            self.world.step(render=False)
            self.ticks = elapsed - SETTLE_TICKS
            if self.ticks >= first_scan and self.ticks % SCAN_TICKS == 0:
                self._scan()
        if self.imu is not None and self.calibration is None:
            self.calibration = self._calibrate()
            # Repeat normal placement after calibration, including the first reset.
            return self._settle(position, orientation)
        # The final sweep supplies clearance and heading beams. Settling
        # contacts and any preceding episode's actions do not carry over.
        self.steps = 0
        self.contact = self.done = False
        self.contact_body = None
        # Align once at the commanded spawn, never re-anchor at a target switch.
        self.odometry = None
        if self.pose_source in ("wheel-imu", "wheel"):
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
        if self.reward_progress is not None:
            self.reward_progress.update(pose[:2])
        self.distance = float(np.linalg.norm(pose[:2] - self.goal))
        return self._target_observation(pose, guidance)

    def _target_observation(self, pose, guidance):
        if self.navigation is not None and self._adapt_navigation_reward:
            self._reward = NavigationReward()
            self._before = self._reward_snapshot(pose)
        return self._observation(guidance), {
            "goal_world_xy": self.goal.copy(), "pose": pose, "guidance_xyyaw": guidance,
            "time_s": self.ticks / PHYSICS_HZ, "history_scans": len(self.history),
            "scan_time_s": self.history[-1][0],
        }

    def _reward_snapshot(self, pose, penultimate=None):
        projection = self.reward_progress if self.reward_progress is not None else self.route_progress
        return snapshot(pose, self.sub_goal, self.distance, projection.progress, self.pedestrians,
                        self._visible_people, pose[2] + self.mount_xyz[2], penultimate)

    def start_round(self, robot_start, crowd_state, continuation_seed, route, continuations=None):
        """Restore a frozen round state exactly, then apply the reset warm-up."""
        if self.navigation is None:
            raise RuntimeError("Sequential rounds need the populated navigation backend")
        # The manifest already contains the walking state. Sampling again here would change the
        # comparison between policies.
        self.pedestrians.restore(crowd_state, continuation_seed, continuations)
        self._use_route(route)
        return self._settle(np.array(robot_start["position"], dtype=np.float32),
                            np.array(robot_start["orientation_wxyz"], dtype=float))

    def set_target(self, route):
        """Advance in place: keep robot, crowd, clock and LiDAR history; restart the target timer."""
        if self.navigation is None:
            raise RuntimeError("Sequential targets need the populated navigation backend")
        self._use_route(route)
        # Only this leg's deadline restarts. The scan clock still measures time from the beginning
        # of the round.
        self.steps = 0
        self.done = False
        pose = self._pose()
        guidance = self._guidance(pose)
        self.route_progress.update(guidance[:2])
        if self.reward_progress is not None:
            self.reward_progress.update(pose[:2])
        # Re-initialize the Eq. 2 potential so a target switch adds no progress reward.
        self.distance = float(np.linalg.norm(pose[:2] - self.goal))
        return self._target_observation(pose, guidance)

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
        # Components are already clipped by the caller. A zero first component means 0.25 m/s. Use
        # −1 to request a stop.
        linear = LINEAR_LIMIT * (1 + action[0]) / 2  # m/s, forward only
        angular = ANGULAR_LIMIT * action[1]  # rad/s, positive for a left turn
        self.contact = False
        self.contact_body = None
        # Retain clearance and heading beams until the next real sweep.
        self._drive(linear, angular)
        # Stage each pedestrian target before advancing PhysX. Sample odometry after motion and take
        # the new sweep on the sixth tick.
        penultimate = None
        for tick in range(ACTION_TICKS):
            if self.pedestrians is not None:
                if self._reward is not None and tick == ACTION_TICKS - 1:
                    penultimate = self.pedestrians.positions.copy()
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
        # Compute the next sub-goal before scoring the heading and building the returned
        # observation. Progress instead measures change in true distance to the fixed destination.
        self._advance_waypoint(guidance)
        if self.reward_progress is not None:
            self.reward_progress.update(pose[:2])
            reward_goal = self.reward_progress.sub_goal
        else:
            reward_goal = self.sub_goal
        parts, collision, success, deadline = self._reward_outcome(
            self.distance, distance, self.clearance, angular, self.contact, self.steps >= self.max_steps,
            self._heading_reward(local_goal((pose[0], pose[1], pose[3]), reward_goal),
                                 self.heading_beams),
        )
        self.distance = distance
        if self._reward is not None:
            after = self._reward_snapshot(pose, penultimate)
            parts, decision = self._reward.evaluate(
                self._before, after, action, parts, collision, success, deadline)
            self._before = after
        # The Meng deadline is part of the task. Retain the historical fixture's
        # time-limit truncation for its legacy policy and diagnostics.
        terminated = collision or success or (deadline and self.terminal_deadline)
        truncated = deadline and not self.terminal_deadline
        self.done = terminated or truncated
        if self.done:
            self._drive(0, 0)
        # This diagnostic dictionary goes to the monitor and evaluator. SB3 supplies only the
        # observation dictionary to the policy.
        info = {"pose": pose, "guidance_xyyaw": guidance, "time_s": self.ticks / PHYSICS_HZ, "collision": collision,
                "contact": self.contact, "contact_body": self.contact_body, "is_success": success,
                "timeout": deadline, "reward_components": parts,
                "clearance_m": self.clearance, "history_scans": len(self.history),
                "scan_time_s": self.history[-1][0]}
        if self._reward is not None:
            info["reward_decision"] = decision
        if self.ros_odom is not None:
            info["ros_odom"] = self.ros_odom.diagnostics()
            info["reward_sub_goal"] = reward_goal.copy()
        if isinstance(self.odometry, FusedOdometry):
            info["fusion"] = self.odometry.diagnostics.copy()
        return self._observation(guidance), sum(parts.values()), terminated, truncated, info

    def close(self):
        self._drive(0, 0)
        # Release callbacks before clearing the world and removing the temporary USD overlay.
        self.contact_subscription = None
        if self.ros_odom is not None:
            self.ros_odom.close()
        if self.imu is not None:
            self.imu.reset()
        self.world.stop()
        self.world.clear_instance()
        self.overlay.cleanup()
