"""Inspect the Jackal wheel drives and capture live wheel and floor contacts."""

import asyncio
import json
import math
from pathlib import Path
import runpy
from statistics import median
import time

import omni.graph.core as og
import omni.kit.app
import omni.physx
import omni.timeline
import omni.usd
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
import warp as wp

TRACE = runpy.run_path(str(Path(__file__).with_name("trace_yaw.py")))
ROOT = TRACE["ROOT"]
GRAPH = TRACE["GRAPH"]
WHEELS = {
    f"{axle}_{side}": (f"{axle}_{side}_wheel_joint_01", f"{ROOT}/{axle}_{side}_wheel_link")
    for axle in ("front", "rear")
    for side in ("left", "right")
}
FLOOR = "/root/hospital/GroundPlane/CollisionPlane"
JOINT_ATTRIBUTES = (
    "physics:axis", "physics:jointEnabled", "physics:collisionEnabled",
    "physics:excludeFromArticulation", "physics:lowerLimit", "physics:upperLimit",
    "physics:localPos0", "physics:localPos1", "physics:localRot0", "physics:localRot1",
)
DRIVE_ATTRIBUTES = (
    "type", "stiffness", "damping", "maxForce", "targetPosition", "targetVelocity",
)
CONTACT_CAPACITY = 128
REST_LINEAR_M_S = 0.01
REST_CHASSIS_RAD_S = 0.01
REST_WHEEL_RAD_S = 0.05
REST_COMPARISON_FIELDS = (
    "articulation_com_world_m", "four_contact_centroid_world_m",
    "floor_impulse_center_world_m", "floor_impulse_center_minus_com_xy_m",
)


def cylinder_geometry(stage, setup):
    """Return enabled cylinder geometry expressed in each wheel's rigid frame."""
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise RuntimeError("The stationary cylinder audit requires a Z-up stage")
    cache = UsdGeom.XformCache()
    geometry = {}
    for side, wheel in setup.items():
        candidates = [stage.GetPrimAtPath(collider["path"]) for collider in wheel["colliders"]
                      if collider["active"] and collider["settings"].get("physics:collisionEnabled") == "True"]
        cylinders = [prim for prim in candidates if prim.IsA(UsdGeom.Cylinder)]
        if len(cylinders) != 1:
            raise RuntimeError(f"Expected one enabled cylinder for {side}, found {len(cylinders)}")
        prim = cylinders[0]
        cylinder = UsdGeom.Cylinder(prim)
        body_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(wheel["wheel_body"]))
        # Keep authored scale in the shape transform. Live link poses are rigid.
        rigid_world = Gf.Matrix4d(1).SetRotate(body_world.ExtractRotation())
        rigid_world.SetTranslateOnly(body_world.ExtractTranslation())
        relative = cache.GetLocalToWorldTransform(prim) * rigid_world.GetInverse()
        axis = "XYZ".index(cylinder.GetAxisAttr().Get())
        basis = [Gf.Vec3d(*(float(i == j) for i in range(3))) for j in range(3)]
        center = relative.ExtractTranslation()
        vectors = [relative.TransformDir(vector) for vector in basis]
        radius = cylinder.GetRadiusAttr().Get()
        half_length = cylinder.GetHeightAttr().Get() / 2
        geometry[side] = (center, vectors, axis, radius, half_length)
        wheel["height_cylinder_path"] = str(prim.GetPath())
    return geometry


def cylinder_heights(geometry, transforms, links, metres_per_unit, floor_z_m):
    heights = {}
    for side, (center, vectors, axis, radius, half_length) in geometry.items():
        x, y, z, qx, qy, qz, qw = map(float, transforms[links[side]])
        rotation = Gf.Rotation(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)).GetNormalized())
        vertical = [rotation.TransformDir(vector)[2] for vector in vectors]
        extent = (half_length * abs(vertical[axis])
                  + radius * math.hypot(*(value for i, value in enumerate(vertical) if i != axis)))
        center_z = (z + rotation.TransformDir(center)[2]) * metres_per_unit
        low_z = center_z - extent * metres_per_unit
        heights[side] = {
            "cylinder_center_world_z_m": center_z,
            "cylinder_lowest_world_z_m": low_z,
            "cylinder_vertical_extent_m": 2 * extent * metres_per_unit,
            "cylinder_floor_gap_m": low_z - floor_z_m if floor_z_m is not None else None,
        }
    lowest = min(wheel["cylinder_lowest_world_z_m"] for wheel in heights.values())
    for wheel in heights.values():
        wheel["cylinder_lowest_above_lowest_wheel_m"] = wheel["cylinder_lowest_world_z_m"] - lowest
    return heights


def summarize_rest(samples):
    stationary = [row for row in samples if row["stationary"]]
    paired = []
    for row in stationary:
        values = [row["wheels"][side]["floor_normal_impulse_sum"] for side in WHEELS]
        if all(value is not None for value in values) and sum(values) > 0:
            paired.append((values, sum(values)))
    result = {"stationary_samples": len(stationary), "paired_loaded_samples": len(paired), "wheels": {}}
    for key in REST_COMPARISON_FIELDS:
        values = [row[key] for row in stationary if row[key] is not None]
        result[key] = [median(axis) for axis in zip(*values, strict=True)] if values else None
    result["four_contact_location_samples"] = sum(row["four_contact_centroid_world_m"] is not None
                                                  for row in stationary)
    diagonal = [index for index, side in enumerate(WHEELS) if side in ("front_left", "rear_right")]
    result["front_left_rear_right_impulse_share"] = (
        median(sum(values[index] for index in diagonal) / total for values, total in paired)
        if paired else None
    )
    for index, side in enumerate(WHEELS):
        fields = {}
        for key in ("cylinder_center_world_z_m", "cylinder_lowest_world_z_m",
                    "cylinder_vertical_extent_m", "cylinder_floor_gap_m",
                    "cylinder_lowest_above_lowest_wheel_m", "floor_contact_points"):
            values = [row["wheels"][side][key] for row in stationary if row["wheels"][side][key] is not None]
            fields[key] = median(values) if values else None
        fields["floor_normal_impulse_sum"] = median(values[index] for values, _ in paired) if paired else None
        fields["floor_normal_impulse_share"] = median(values[index] / total for values, total in paired) if paired else None
        points = [row["wheels"][side]["floor_contact_centroid_world_m"] for row in stationary
                  if row["wheels"][side]["floor_contact_centroid_world_m"] is not None]
        fields["floor_contact_centroid_world_m"] = (
            [median(axis) for axis in zip(*points, strict=True)] if points else None
        )
        result["wheels"][side] = fields
    return result


def compare_mass_and_contacts(masses, local_coms, transforms, wheels, metres_per_unit):
    weighted_com = Gf.Vec3d(0)
    for mass, local, transform in zip(masses, local_coms, transforms, strict=True):
        x, y, z, qx, qy, qz, qw = map(float, transform)
        rotation = Gf.Rotation(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)).GetNormalized())
        world = Gf.Vec3d(x, y, z) + rotation.TransformDir(Gf.Vec3d(*local))
        weighted_com += mass * world
    com = weighted_com * (metres_per_unit / sum(masses))
    support_points = [wheel["floor_contact_centroid_world_m"] for wheel in wheels.values()]
    impulses = [wheel["floor_normal_impulse_sum"] for wheel in wheels.values()]
    center = None
    if all(value is not None for value in impulses) and sum(impulses) > 0:
        center = [
            sum(wheel["floor_impulse_center_world_m"][axis] * impulse
                for wheel, impulse in zip(wheels.values(), impulses, strict=True) if impulse > 0)
            / sum(impulses)
            for axis in range(3)
        ]
    return {
        "articulation_com_world_m": list(com),
        "four_contact_centroid_world_m": [
            sum(axis) / len(support_points) for axis in zip(*support_points, strict=True)
        ] if all(point is not None for point in support_points) else None,
        "floor_impulse_center_world_m": center,
        "floor_impulse_center_minus_com_xy_m": [center[i] - com[i] for i in range(2)]
        if center is not None else None,
    }


def prepare_contacts():
    """Enable contact reports in the current stage session before pressing Play."""
    if not omni.timeline.get_timeline_interface().is_stopped():
        raise RuntimeError("Click Stop before preparing wheel contact reports")
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("Open the hospital Jackal stage first")
    wheels = [stage.GetPrimAtPath(path) for _, path in WHEELS.values()]
    for wheel, (_, path) in zip(wheels, WHEELS.values(), strict=True):
        if not wheel or not wheel.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"Missing wheel rigid body: {path}")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for wheel in wheels:
            reporter = PhysxSchema.PhysxContactReportAPI.Apply(wheel)
            if not reporter or not reporter.CreateThresholdAttr().Set(0.0):
                raise RuntimeError(f"Could not enable contact reports on {wheel.GetPath()}")
    print("Four-wheel contact reports enabled in the session layer. Press Play.")


def attributes(prim, names):
    return {name: str(value) for name in names
            if (attribute := prim.GetAttribute(name)) and (value := attribute.Get()) is not None}


def inspect_wheels(stage):
    root = stage.GetPrimAtPath(ROOT)
    if not root:
        raise RuntimeError(f"Open the hospital scene containing {ROOT}")
    joints = {prim.GetName(): prim for prim in Usd.PrimRange(root, Usd.PrimAllPrimsPredicate)
              if prim.IsA(UsdPhysics.RevoluteJoint)}
    result = {}
    for side, (name, path) in WHEELS.items():
        joint, wheel = joints.get(name), stage.GetPrimAtPath(path)
        if joint is None or not wheel:
            raise RuntimeError(f"Missing {name} or {path}")
        axis_name = joint.GetAttribute("physics:axis").Get()
        axis = Gf.Vec3d(*(float(axis_name == a) for a in "XYZ"))
        axes = {}
        for slot in (0, 1):
            rotation = joint.GetAttribute(f"physics:localRot{slot}").Get()
            if rotation is not None:
                axes[f"body{slot}"] = list(Gf.Rotation(Gf.Quatd(rotation)).TransformDir(axis))
        colliders = []
        for child in Usd.PrimRange(wheel, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
            if not child.HasAPI(UsdPhysics.CollisionAPI):
                continue
            material, _ = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial("physics")
            colliders.append({
                "path": str(child.GetPath()),
                "active": child.IsActive(),
                "settings": attributes(child, (
                    "physics:collisionEnabled", "physics:approximation", "axis", "radius", "height",
                    "physxCollision:contactOffset", "physxCollision:restOffset",
                )),
                "physics_material": str(material.GetPath()) if material else None,
                "friction": attributes(material.GetPrim(), (
                    "physics:staticFriction", "physics:dynamicFriction", "physxMaterial:frictionCombineMode",
                )) if material else {},
            })
        result[side] = {
            "joint": str(joint.GetPath()),
            "active": joint.IsActive(),
            "bodies": {f"body{i}": [str(t) for t in joint.GetRelationship(f"physics:body{i}").GetTargets()]
                       for i in (0, 1)},
            "joint_attributes": attributes(joint, JOINT_ATTRIBUTES),
            "axis_in_body_frames": axes,
            "angular_drive": attributes(joint, [f"drive:angular:physics:{key}" for key in DRIVE_ATTRIBUTES]),
            "wheel_body": path,
            "contact_report_threshold": wheel.GetAttribute("physxContactReport:threshold").Get()
            if wheel.HasAPI(PhysxSchema.PhysxContactReportAPI) else None,
            "rigid_body": attributes(wheel, (
                "physics:rigidBodyEnabled", "physics:kinematicEnabled", "physics:mass", "physics:diagonalInertia",
            )),
            "colliders": colliders,
        }
    return result


def read_contacts(view, *, metres_per_unit=None):
    # dt=1 returns impulse-scaled magnitudes. Contacts may be against any body.
    forces, points, _, _, counts, starts, actor_ids = view.get_raw_contact_data(dt=1.0)
    count = int(counts.numpy()[0])
    start = int(starts.numpy()[0])
    if count > CONTACT_CAPACITY or (count and start + count > CONTACT_CAPACITY):
        raise RuntimeError("Contact buffer exhausted")
    if not count:
        return {"contact_points": 0, "normal_impulse_sum": 0.0, "contact_actor_paths": [],
                "floor_contact_points": 0, "floor_normal_impulse_sum": 0.0}
    segment = slice(start, start + count)
    impulses = forces.numpy()[segment].ravel()
    ids_cpu = wp.array(actor_ids.numpy()[segment], dtype=wp.uint64, device="cpu")
    paths = view.get_other_actor_paths_from_ids(ids_cpu)
    floor_indices = [index for index, path in enumerate(paths) if path == FLOOR]
    floor_impulses = [abs(float(impulses[index])) for index in floor_indices]
    result = {
        "contact_points": count,
        "normal_impulse_sum": sum(abs(float(value)) for value in impulses),
        "contact_actor_paths": sorted(set(paths)),
        "floor_contact_points": len(floor_impulses) if all(paths) else None,
        "floor_normal_impulse_sum": sum(floor_impulses) if all(paths) else None,
    }
    if metres_per_unit is not None and floor_indices and all(paths):
        floor_points = points.numpy()[segment][floor_indices]
        if not all(math.isfinite(float(value)) for point in floor_points for value in point):
            raise RuntimeError("PhysX returned a non-finite floor contact position")
        total = sum(floor_impulses)
        result["floor_contact_centroid_world_m"] = [
            metres_per_unit * sum(map(float, axis)) / len(floor_indices)
            for axis in zip(*floor_points, strict=True)
        ]
        if total > 0:
            result["floor_impulse_center_world_m"] = [
                metres_per_unit * sum(float(value) * impulse
                                      for value, impulse in zip(axis, floor_impulses, strict=True)) / total
                for axis in zip(*floor_points, strict=True)
            ]
    return result


def collect_floor_shapes(headers, stage_id, wheel_ids, floor_id, shapes):
    for header in headers:
        if header.stage_id != stage_id or not header.num_contact_data:
            continue
        if header.collider1 == floor_id or header.actor1 == floor_id:
            wheel, collider = wheel_ids.get(header.actor0), header.collider0
        elif header.collider0 == floor_id or header.actor0 == floor_id:
            wheel, collider = wheel_ids.get(header.actor1), header.collider1
        else:
            continue
        if wheel is not None:
            shapes[wheel].add(str(PhysicsSchemaTools.intToSdfPath(collider)))


def summarize(samples):
    summary = {}
    for label, sign in (("positive_yaw", 1), ("negative_yaw", -1)):
        selected = [row for row in samples if row["yaw_input_rad_s"] * sign > 0]
        late = selected[len(selected) // 2:]
        entry = {"samples": len(selected), "late_sample_count": len(late)}
        for side in WHEELS:
            rows = [row["wheels"][side] for row in late]
            fields = ("graph_target_rad_s", "physics_target_rad_s", "measured_speed_rad_s",
                      "contact_points", "normal_impulse_sum",
                      "floor_contact_points", "floor_normal_impulse_sum")
            entry[side] = {}
            for key in fields:
                values = [row[key] for row in rows if row.get(key) is not None]
                entry[side][key] = median(values) if values else None
            paths = {path for row in rows for path in (row.get("contact_actor_paths") or [])}
            entry[side]["contact_actor_paths"] = sorted(paths) if entry[side]["contact_points"] is not None else None
            entry[side]["reported_floor_collider_paths"] = sorted({
                path for sample in selected
                for path in sample["wheels"][side]["reported_floor_collider_paths"]
            })
        summary[label] = entry
    return summary


async def capture(output_dir, wall_seconds, *, rest=False):
    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_playing():
        raise RuntimeError("Press Play before starting the rear-wheel diagnostic")
    stage = omni.usd.get_context().get_stage()
    setup = inspect_wheels(stage)
    simulation, view, chassis_index, indices = TRACE["open_runtime"]("physx")
    if rest:
        geometry = cylinder_geometry(stage, setup)
        link_names = list(view.shared_metatype.link_names)
        links = {side: link_names.index(path.rsplit("/", 1)[1]) for side, (_, path) in WHEELS.items()}
        metres_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
        mass_units = UsdPhysics.GetStageKilogramsPerUnit(stage)
        masses = [float(value) * mass_units for value in view.get_masses().numpy()[0, :len(link_names)]]
        local_coms = [list(map(float, value)) for value in view.get_coms().numpy()[0, :len(link_names), :3]]
        if (not all(math.isfinite(mass) and mass >= 0 for mass in masses) or sum(masses) <= 0
                or not all(math.isfinite(value) for xyz in local_coms for value in xyz)):
            raise RuntimeError("PhysX returned invalid articulation mass properties")
        floor = stage.GetPrimAtPath(FLOOR)
        floor_z_m = None
        if floor and floor.GetTypeName() == "Plane":
            floor_world = UsdGeom.XformCache().GetLocalToWorldTransform(floor)
            floor_axis = "XYZ".index(floor.GetAttribute("axis").Get())
            normal = floor_world.GetInverse().GetTranspose().TransformDir(
                Gf.Vec3d(*(float(i == floor_axis) for i in range(3)))).GetNormalized()
            if math.isclose(abs(normal[2]), 1.0, abs_tol=1e-6):
                floor_z_m = floor_world.ExtractTranslation()[2] * metres_per_unit
    contacts, errors = {}, {}
    for side, (_, path) in WHEELS.items():
        try:
            if setup[side]["contact_report_threshold"] != 0.0:
                raise RuntimeError("Stop and run prepare_contacts() before pressing Play")
            contact = simulation.create_rigid_contact_view(path, max_contact_data_count=CONTACT_CAPACITY)
            if contact is None:
                raise RuntimeError(f"PhysX could not create a contact view for {path}")
            if contact.sensor_count != 1:
                raise RuntimeError(f"Expected one contact sensor, found {contact.sensor_count}")
            initial = read_contacts(contact)
            contacts[side] = contact
            print(f"Wheel contact ready ({side}): {initial['floor_contact_points']} floor points")
        except Exception as exc:
            errors[f"{side}_contact"] = str(exc)
            print(f"Wheel contact unavailable ({side}): {exc}")
    graph = {key: og.Controller.attribute(f"{GRAPH}/{TRACE['ATTRIBUTES'][key]}")
             for key in ("controller_yaw_input_rad_s", "front_names", "front_targets_rad_s",
                         "rear_names", "rear_targets_rad_s")}
    output_dir = Path(output_dir)
    with (output_dir / "wheel-setup.json").open("x") as output:
        json.dump(setup, output, indent=2)
    app = omni.kit.app.get_app()
    samples = []
    stage_id = omni.usd.get_context().get_stage_id()
    wheel_ids = {PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path)): side
                 for side, (_, path) in WHEELS.items()}
    floor_id = PhysicsSchemaTools.sdfPathToInt(Sdf.Path(FLOOR))
    shapes = {side: set() for side in WHEELS}

    def on_contact_report(headers, _data):
        try:
            collect_floor_shapes(headers, stage_id, wheel_ids, floor_id, shapes)
        except Exception as exc:
            errors["collider_reports"] = str(exc)

    with (output_dir / "wheel-samples.jsonl").open("x", buffering=1) as output:
        subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact_report)
        print(f"Four-wheel diagnostic active: {output_dir}")
        deadline = time.monotonic() + wall_seconds
        while timeline.is_playing() and time.monotonic() < deadline:
            await app.next_update_async()
            if not timeline.is_playing() or time.monotonic() >= deadline:
                break
            wall_ns = time.time_ns()
            speeds = view.get_dof_velocities().numpy()[0]
            targets = None
            if "physics_targets" not in errors:
                try:
                    targets = view.get_dof_velocity_targets().numpy()[0]
                except Exception as exc:
                    errors["physics_targets"] = str(exc)
            read = TRACE["read_graph"]
            graph_targets = {}
            for axle in ("front", "rear"):
                graph_targets.update(zip(read(graph[f"{axle}_names"]),
                                         read(graph[f"{axle}_targets_rad_s"]), strict=True))
            yaw = float(read(graph["controller_yaw_input_rad_s"]))
            wheels = {}
            for side, (name, _) in WHEELS.items():
                index = indices[name]
                wheel = {
                    "graph_target_rad_s": graph_targets.get(name),
                    "physics_target_rad_s": float(targets[index]) if targets is not None else None,
                    "measured_speed_rad_s": float(speeds[index]),
                    "contact_points": None,
                    "normal_impulse_sum": None,
                    "contact_actor_paths": None,
                    "floor_contact_points": None,
                    "floor_normal_impulse_sum": None,
                    "reported_floor_collider_paths": sorted(shapes[side]),
                }
                shapes[side].clear()
                if rest:
                    wheel.update(floor_contact_centroid_world_m=None, floor_impulse_center_world_m=None)
                if side in contacts:
                    try:
                        wheel.update(read_contacts(contacts[side], metres_per_unit=metres_per_unit if rest else None))
                    except Exception as exc:
                        errors[f"{side}_contact"] = str(exc)
                        del contacts[side]
                wheels[side] = {key: None if isinstance(value, (int, float)) and not math.isfinite(value) else value
                                for key, value in wheel.items()}
            row = {"wall_ns": wall_ns, "yaw_input_rad_s": yaw, "wheels": wheels}
            if rest:
                transforms = view.get_link_transforms().numpy()[0, :len(link_names)]
                velocity = view.get_link_velocities().numpy()[0, chassis_index]
                linear_speed = math.hypot(*velocity[:3]) * metres_per_unit
                angular_speed = math.hypot(*velocity[3:])
                heights = cylinder_heights(geometry, transforms, links, metres_per_unit, floor_z_m)
                for side, wheel in wheels.items():
                    wheel.update(heights[side])
                stationary = (abs(yaw) <= 1e-6 and linear_speed <= REST_LINEAR_M_S
                              and angular_speed <= REST_CHASSIS_RAD_S
                              and all(wheel["physics_target_rad_s"] is not None
                                      and abs(wheel["physics_target_rad_s"]) <= 1e-6
                                      and wheel["measured_speed_rad_s"] is not None
                                      and abs(wheel["measured_speed_rad_s"]) <= REST_WHEEL_RAD_S
                                      for wheel in wheels.values()))
                row.update(stationary=stationary, chassis_linear_speed_m_s=linear_speed,
                           chassis_angular_speed_rad_s=angular_speed)
                row.update(compare_mass_and_contacts(masses, local_coms, transforms, wheels, metres_per_unit))
            samples.append(row)
            output.write(json.dumps(row, allow_nan=False) + "\n")
            await asyncio.sleep(0.05)
        del subscription
    report = {"floor_path": FLOOR, "turns": summarize(samples), "read_errors": errors}
    if rest:
        report["rest"] = {
            "samples": len(samples), "floor_plane_world_z_m": floor_z_m,
            "articulation_mass_kg": sum(masses),
            "runtime_links": {
                name: {"mass_kg": mass, "com_link_m": [value * metres_per_unit for value in local]}
                for name, mass, local in zip(link_names, masses, local_coms, strict=True)
            },
            "limits": {"chassis_linear_m_s": REST_LINEAR_M_S, "chassis_angular_rad_s": REST_CHASSIS_RAD_S,
                       "wheel_rad_s": REST_WHEEL_RAD_S},
            **summarize_rest(samples),
        }
    with (output_dir / "wheel-summary.json").open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print(f"Four-wheel diagnostic saved: {output_dir}")


def start(output_dir, wall_seconds=120):
    task = asyncio.ensure_future(capture(output_dir, wall_seconds))
    task.add_done_callback(TRACE["report_result"])
    return task


def start_rest(output_dir, wall_seconds=8):
    task = asyncio.ensure_future(capture(output_dir, wall_seconds, rest=True))
    task.add_done_callback(TRACE["report_result"])
    return task
