"""Seeded NavMesh routes and physics-only pedestrians for the LiDAR experiment."""

import math
from pathlib import Path

import numpy as np

# Thesis §4.6.1. A pedestrian is a moving collision shape. This module owns route geometry and
# walking state, while IsaacEpisode owns time, sensing and reward.
CROWD_ROOT = "/MengPedestrians"
CROWD_RADIUS = 0.25
CROWD_HEIGHT = 1.7
EVALUATION_SEED = 64117
EVALUATION_ROUTES = 25
ROUTE_MIN_M = 3.0
ROUTE_MAX_M = 12.0
HELD_OUT_RADIUS_M = 0.5


class EmptySample(RuntimeError):
    """The NavMesh returned no candidate for this draw."""


def crowd_settings(path, scene):
    import yaml

    config = yaml.safe_load(path.read_text())["isaacsim.replicator.agent"]
    # Use the same hospital and walkable areas as the interactive configuration. The headless run
    # implements motion itself.
    configured = (path.parent / config["environment"]["base_stage_asset_path"]).resolve()
    if configured != Path(scene).resolve():
        raise ValueError(f"Crowd YAML selects {configured}, expected {scene}")
    group = config["character"]["groups"]["medical"]
    wander, = group["routines"]
    return (group["num"], config["seed"], group["spawn_areas"],
            wander["wander"]["walk"]["navigation_areas"])


def space_waypoints(points, maximum_gap=2.0):
    """Keep corners and insert intermediate targets along longer segments."""
    waypoints = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        # Subdivide each straight edge independently so every original bend survives.
        segments = max(1, math.ceil(np.linalg.norm(end - start) / maximum_gap))
        waypoints.extend(start + (end - start) * (i / segments) for i in range(1, segments + 1))
    return np.array(waypoints)


def path_length(points):
    # Sampling measures full 3-D path length. Guidance later projects onto the horizontal plane.
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def endpoint_conflict(start, end, pairs, radius=HELD_OUT_RADIUS_M, *, include_reverse=True):
    """Return whether start/end lie within radius of a held-out pair's endpoints.

    The reverse direction is also rejected by default, so a training route cannot
    revisit an evaluation start/goal pair by swapping its ends.
    """
    start, end = np.asarray(start, dtype=float)[:2], np.asarray(end, dtype=float)[:2]
    # Both ends must match the same held-out leg. A shared corridor or a single shared endpoint is
    # allowed.
    for first, last in pairs:
        first, last = np.asarray(first, dtype=float)[:2], np.asarray(last, dtype=float)[:2]
        if np.linalg.norm(first - start) < radius and np.linalg.norm(last - end) < radius:
            return True
        if include_reverse and np.linalg.norm(last - start) < radius and np.linalg.norm(first - end) < radius:
            return True
    return False


def corridor_overlap(route, references, radius=HELD_OUT_RADIUS_M, spacing=0.25):
    """Fraction of a route's arc length lying within radius of any reference polyline.

    This describes shared corridors; it is reported, not used to reject routes,
    because training and evaluation share one hospital's hallways.
    """
    route = np.asarray(route, dtype=float)[:, :2]
    samples, weights = [], []
    for start, end in zip(route[:-1], route[1:]):
        length = np.linalg.norm(end - start)
        if length == 0:
            continue
        count = math.ceil(length / spacing)
        # Use midpoint samples weighted by the arc length they represent. Dense waypoint spacing
        # should not make a short stretch dominate the estimate.
        samples.extend(start + (end - start) * ((i + 0.5) / count) for i in range(count))
        weights.extend([length / count] * count)
    if not samples:
        return 0.0
    samples = np.array(samples)
    # Mark the union of nearby corridors so overlapping references cannot count a sample twice.
    near = np.zeros(len(samples), dtype=bool)
    for reference in references:
        reference = np.asarray(reference, dtype=float)[:, :2]
        for start, end in zip(reference[:-1], reference[1:]):
            delta = end - start
            length = float(np.dot(delta, delta))
            fraction = np.zeros(len(samples)) if length == 0 else np.clip(
                (samples - start) @ delta / length, 0.0, 1.0)
            near |= np.linalg.norm(samples - (start + fraction[:, None] * delta), axis=1) <= radius
    return float(np.average(near, weights=weights))


class HospitalNavigation:
    def __init__(self, spawn_areas, walk_areas, static_overlap):
        self.static_overlap = static_overlap
        import omni.anim.navigation.core as nav

        # Bake once per process. A seed fixes a sampling stream on this mesh, so we also keep the
        # resulting coordinates for exact replay.
        self.interface = nav.acquire_interface()
        if not self.interface.start_navmesh_baking_and_wait():
            raise RuntimeError("Hospital NavMesh bake failed")
        self.mesh = self.interface.get_navmesh()
        if self.mesh is None:
            raise RuntimeError("Hospital NavMesh is missing")
        self.spawn_probabilities = self._probabilities(spawn_areas)
        self.walk_probabilities = self._probabilities(walk_areas)
        # The hospital bake's minimum height preserves its authored walkability.
        height = self.mesh.get_agent_min_height()
        self.robot = nav.NavAgentDesc(radius=0.36, height=height, collision_gap=0.0)
        self.pedestrian = nav.NavAgentDesc(radius=CROWD_RADIUS, height=height, collision_gap=0.0)

    def _probabilities(self, areas):
        # The API expects a weight for every baked area in index order, including disabled areas.
        indices = {self.interface.find_area(name) for name in areas}
        if not indices or -1 in indices:
            raise RuntimeError(f"Unknown hospital NavMesh areas: {areas}")
        return [float(i in indices) for i in range(self.mesh.get_area_count())]

    def seed(self, stream, seed):
        # Separate stream names keep pedestrian resampling from consuming the robot's next draw.
        self.interface.set_random_seed(stream, int(seed) % (2**31 - 1))

    def point(self, stream, agent, probabilities):
        point = self.mesh.query_random_point(stream, area_probabilities=probabilities, agent=agent)
        if point is None:
            raise EmptySample(f"No walkable sample for {stream}")
        return np.array(tuple(point), dtype=float)

    def path(self, start, end, agent):
        result = self.mesh.query_shortest_path(start_pos=tuple(start), end_pos=tuple(end), agent=agent)
        if result is None:
            return None
        points = np.array([tuple(point) for point in result.get_points()])
        return points if len(points) >= 2 else None

    def robot_route(self, stream, endpoint_valid, held_out=(), *, include_reverse=True, start=None):
        """Sample a reachable 3-12 m route, optionally from a fixed start.

        held_out holds (start, end) endpoint pairs. The legacy startup split keeps
        its original same-direction rule with include_reverse=False.
        """
        # The previous target anchors a linked leg. During training both endpoints are sampled
        # afresh.
        fixed_start = start
        for attempt in range(500):
            try:
                start = (self.point(stream, self.robot, self.walk_probabilities)
                         if fixed_start is None else np.asarray(fixed_start, dtype=float))
                end = self.point(stream, self.robot, self.walk_probabilities)
            except EmptySample:
                # A missing candidate consumes one attempt. Do not change validation or crowd draws.
                if stream != "robot_train":
                    raise
                print(f"Empty NavMesh sample for {stream} at attempt {attempt + 1}/500", flush=True)
                continue
            if np.linalg.norm(end[:2] - start[:2]) < ROUTE_MIN_M:
                continue
            if endpoint_conflict(start, end, held_out, include_reverse=include_reverse):
                continue
            if not ((fixed_start is not None or endpoint_valid(start)) and endpoint_valid(end)):
                continue
            # Require a connected NavMesh path, screen its swept footprint, then check length again
            # because a detour can lengthen the path.
            points = self.path(start, end, self.robot)
            if points is not None and ROUTE_MIN_M <= path_length(points) <= ROUTE_MAX_M:
                from .route_clearance import repair
                route = repair(space_waypoints(points), self.static_overlap)
                if route is not None and ROUTE_MIN_M <= path_length(route) <= ROUTE_MAX_M:
                    return route
        raise RuntimeError("Unable to sample a reachable hospital route")


class Pedestrians:
    """Kinematic capsules following seeded routes at simulation tick cadence."""

    def __init__(self, stage, navigation, count):
        from pxr import Gf, UsdGeom, UsdPhysics

        self.navigation = navigation
        self.names = []
        self.positions = np.empty((count, 3))
        for index in range(count):
            name = f"{CROWD_ROOT}/person_{index:02d}"
            body = UsdGeom.Capsule.Define(stage, name)
            body.CreateRadiusAttr(CROWD_RADIUS)
            # USD specifies the cylindrical part only. Adding the two hemispheres yields 1.7 m from
            # feet to crown.
            body.CreateHeightAttr(CROWD_HEIGHT - 2 * CROWD_RADIUS)
            body.CreateAxisAttr("Z")
            usd_body = body.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(usd_body).CreateKinematicEnabledAttr(True)
            UsdPhysics.CollisionAPI.Apply(usd_body)
            # Park the shapes below the floor until the first reset assigns valid positions.
            body.AddTranslateOp().Set(Gf.Vec3d(0, 0, -10 - index * 2))
            self.names.append(name)

    def bind_physics(self, simulation_view):
        if not self.names:
            return
        self.rigid_bodies = simulation_view.create_rigid_body_view(f"{CROWD_ROOT}/person_*")
        # The physics view can enumerate prims differently. Map each stable pedestrian name to its
        # actual row before submitting transforms.
        order = {str(path): index for index, path in enumerate(self.rigid_bodies.prim_paths)}
        if set(order) != set(self.names):
            raise RuntimeError("PhysX did not instantiate every configured pedestrian")
        self.indices = np.array([order[name] for name in self.names], dtype=np.uint32)
        self.targets = np.zeros((len(self.names), 7), dtype=np.float32)
        self.targets[:, 6] = 1

    def _write_transforms(self, *, reset=False):
        if not self.names:
            return
        self.targets[self.indices, :3] = self.positions
        # Stored paths track feet. PhysX expects the capsule centre and a quaternion with the scalar
        # last.
        self.targets[:, 2] += CROWD_HEIGHT / 2
        # Teleport only at reset. Subsequent kinematic targets let PhysX resolve motion during the
        # next tick.
        if reset:
            self.rigid_bodies.set_transforms(self.targets, self.indices)
        self.rigid_bodies.set_kinematic_targets(self.targets, self.indices)

    def _path(self, start):
        nav = self.navigation
        for _ in range(30):
            target = nav.point("crowd", nav.pedestrian, nav.walk_probabilities)
            path = nav.path(start, target, nav.pedestrian)
            if path is not None and path_length(path) >= 2.0:
                return path
        return None

    def reset(self, seed, robot_start):
        self.frozen_routes = None
        nav = self.navigation
        nav.seed("crowd", seed)
        # A person keeps the same speed across path renewals. Two walkers can cross because these
        # trajectories have no social-force response.
        self.speeds = np.random.default_rng(seed).uniform(0.65, 1.25, len(self.names))
        self.paths = []
        self.waypoints = [0] * len(self.names)
        for i in range(len(self.names)):
            for _ in range(300):
                start = nav.point("crowd", nav.pedestrian, nav.spawn_probabilities)
                # At spawn keep a metre from the robot and 60 cm between centres. These limits apply
                # only at initialisation.
                if (np.linalg.norm(start[:2] - robot_start[:2]) >= 1.0
                        and np.all(np.linalg.norm(self.positions[:i, :2] - start[:2], axis=1) >= 0.6)):
                    path = self._path(start)
                    if path is not None:
                        break
            else:
                raise RuntimeError(f"Unable to place pedestrian {i} on a non-overlapping walking route")
            self.positions[i] = start
            self.paths.append(path)
            self.waypoints[i] = 1
        self._write_transforms(reset=True)

    def snapshot(self):
        """Return the exact JSON-serializable crowd state for manifest replay."""
        return {"positions": self.positions.tolist(), "speeds": np.asarray(self.speeds).tolist(),
                "paths": [np.asarray(path).tolist() for path in self.paths],
                "waypoints": [int(index) for index in self.waypoints]}

    def restore(self, state, continuation_seed, continuations=None):
        """Restore a frozen crowd state and reseed its future route choices."""
        # First restore the walkers' cursors. The seed can supply future choices only when no
        # explicit continuation list was loaded.
        self.load_paths(state, continuations)
        self.navigation.seed("crowd", continuation_seed)
        self._write_transforms(reset=True)

    def load_paths(self, state, continuations):
        """Load walking geometry without touching the stage or the NavMesh."""
        positions = np.array(state["positions"], dtype=float).reshape(-1, 3)
        if positions.shape != self.positions.shape:
            raise ValueError(f"Manifest crowd has {len(positions)} people; the scene has {len(self.positions)}")
        if not (len(state["speeds"]) == len(state["paths"]) == len(state["waypoints"]) == len(positions)):
            raise ValueError("Manifest crowd state fields have inconsistent lengths")
        self.positions[:] = positions
        self.speeds = np.array(state["speeds"], dtype=float)
        self.paths = [np.array(path, dtype=float) for path in state["paths"]]
        self.waypoints = [int(index) for index in state["waypoints"]]
        if continuations is not None and len(continuations) != len(positions):
            raise ValueError("Missing or extra pedestrian continuation lists")
        # An empty frozen list is intentional. Exhaustion must fail instead of silently generating a
        # different trajectory.
        self.frozen_routes = None if continuations is None else [iter(paths) for paths in continuations]

    def plan_continuations(self, state, seed, seconds, *, prefix=None):
        """Generate enough frozen walking paths to cover the full round action budget."""
        self.navigation.seed("crowd", seed)
        plans = []
        for position, speed, initial, waypoint in zip(
            state["positions"], state["speeds"], state["paths"], state["waypoints"]
        ):
            path = np.asarray(initial)
            # Subtract the untravelled part of the current path from the distance needed for the
            # entire round.
            remaining = speed * seconds - path_length(np.vstack((position, path[waypoint:])))
            # Extending a sealed validation panel must preserve every original path.
            choices = [] if prefix is None else list(prefix[len(plans)])
            for saved in choices:
                start = path[-1]
                path = np.asarray(saved)
                remaining -= path_length(np.vstack((start, path[1:])))
            # Include a further path at exact equality because advance() renews a path on reaching
            # its final waypoint.
            while remaining >= 0:
                start = path[-1]
                next_path = self._path(start)
                path = path[::-1] if next_path is None else next_path
                # Runtime begins at the exact previous endpoint and advances to waypoint 1.
                distance = path_length(np.vstack((start, path[1:])))
                if distance <= 0 or len(choices) >= 5000:
                    raise RuntimeError("Unable to freeze a complete walking continuation")
                remaining -= distance
                choices.append(path.tolist())
            plans.append(choices)
        return plans

    def start_route_capture(self, *, ticks=False):
        """Record every new path plus the XYZ coordinates for the current action."""
        # Training stores per-tick positions as well as future path choices. Some geometric probes
        # need only the path choices.
        self.capture_ticks = [] if ticks else None
        self.route_capture = [[] for _ in self.paths]

    def stop_route_capture(self):
        captured = self.route_capture
        self.route_capture = None
        self.capture_ticks = None
        return captured

    def step(self, dt):
        self.advance(dt)
        self._write_transforms()

    def advance(self, dt):
        """Advance the exact walking state for one physics tick."""
        for i, position in enumerate(self.positions):
            remaining = self.speeds[i] * dt
            # Spend this tick's distance across as many corners as necessary. Discarding the
            # remainder would slow walkers near vertices.
            while remaining > 1e-8:
                target = self.paths[i][self.waypoints[i]]
                delta = target - position
                distance = np.linalg.norm(delta)
                if distance > remaining:
                    position += delta * (remaining / distance)
                    break
                position[:] = target
                remaining -= distance
                self.waypoints[i] += 1
                if self.waypoints[i] == len(self.paths[i]):
                    # Online walking requests a new route and can backtrack. A frozen comparison
                    # consumes the exact next recorded polyline.
                    if getattr(self, "frozen_routes", None) is None:
                        path = self._path(position)
                        self.paths[i] = self.paths[i][::-1] if path is None else path
                    else:
                        path = next(self.frozen_routes[i], None)
                        if path is None:
                            raise RuntimeError(f"Frozen crowd paths exhausted for pedestrian {i}")
                        self.paths[i] = np.asarray(path)
                    if getattr(self, "route_capture", None) is not None:
                        self.route_capture[i].append(self.paths[i].tolist())
                    self.waypoints[i] = 1
        if getattr(self, "capture_ticks", None) is not None:
            # One contiguous frame per physics tick, ordered by pedestrian, then x, y, z.
            # TrainingPaths groups six frames into one action.
            self.capture_ticks.append(self.positions.astype("<f8", copy=False).tobytes())
