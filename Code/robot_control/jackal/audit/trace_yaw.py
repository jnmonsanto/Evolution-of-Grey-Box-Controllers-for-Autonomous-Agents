"""Sample Jackal graph commands and PhysX runtime state from Isaac Script Editor."""

import asyncio
import json
import math
from pathlib import Path
import time

import omni.graph.core as og
import omni.kit.app
import omni.physics.tensors as tensors
import omni.timeline
import omni.usd

ROOT = "/root/hospital/jackal"
GRAPH = ROOT + "/Graphs/differential_controller"
ATTRIBUTES = {
    "twist_angular_xyz_rad_s": "ros2_subscribe_twist.outputs:angularVelocity",
    "controller_yaw_input_rad_s": "DifferentialController.inputs:angularVelocity",
    "controller_wheel_targets_rad_s": "DifferentialController.outputs:velocityCommand",
    "front_names": "ArticulationController.inputs:jointNames",
    "front_targets_rad_s": "ArticulationController.inputs:velocityCommand",
    "rear_names": "RearArticulationController.inputs:jointNames",
    "rear_targets_rad_s": "RearArticulationController.inputs:velocityCommand",
}


def read_graph(attribute):
    value = og.Controller.get(attribute)
    if value is None:
        raise ValueError("graph attribute returned no value")
    if isinstance(value, (str, int, float)):
        return value
    return [item if isinstance(item, str) else float(item) for item in value]


def open_runtime(backend):
    stage_id = omni.usd.get_context().get_stage_id()
    simulation = tensors.create_simulation_view("warp", stage_id=stage_id, backend=backend)
    simulation.set_subspace_roots("/")
    view = simulation.create_articulation_view(ROOT)
    if view.count != 1:
        raise RuntimeError(f"Expected one Jackal articulation, got {view.count}")
    meta = view.shared_metatype
    link_index = list(meta.link_names).index("base_link")
    dofs = list(meta.dof_names)
    wheels = {name: index for index, name in enumerate(dofs)
              if "wheel" in name and "joint" in name}
    if len(wheels) != 4:
        raise RuntimeError(f"Expected four wheel DOFs, found {list(wheels)}")
    # Check first read as well as construction. Some views initialize but cannot read.
    view.get_dof_velocities().numpy()[0]
    view.get_link_transforms().numpy()[0, link_index]
    return simulation, view, link_index, wheels


async def capture(path, wall_seconds=90):
    """Capture on Kit updates without blocking playback or publishing commands."""
    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_playing():
        raise RuntimeError("Run trace_yaw.py while Isaac is in Play")
    runtime = None
    runtime_backend = None
    runtime_errors = {}
    for backend in ("physx", "newton"):
        try:
            runtime = open_runtime(backend)
        except Exception as exc:
            runtime_errors[backend] = str(exc)
        else:
            runtime_backend = backend
            break
    if runtime is None:
        print(f"Physics tensor state unavailable. Capturing graph values only: {runtime_errors}")
    else:
        print(f"Yaw trace physics backend: {runtime_backend}")
    attrs = {key: og.Controller.attribute(GRAPH + "/" + suffix)
             for key, suffix in ATTRIBUTES.items()}
    path = Path(path)
    app = omni.kit.app.get_app()
    with path.open("x", buffering=1) as output:
        print(f"Yaw trace active: {path}")
        deadline = time.monotonic() + wall_seconds
        while time.monotonic() < deadline and timeline.is_playing():
            await app.next_update_async()
            if not timeline.is_playing() or time.monotonic() >= deadline:
                break
            wall_ns = time.time_ns()
            row = {
                "wall_ns": wall_ns,
                "runtime_backend": runtime_backend,
                "runtime_errors": runtime_errors,
                "chassis_yaw_rad": None,
                "wheel_speed_rad_s": {},
                "graph": {},
                "graph_errors": {},
            }
            if runtime is not None:
                _, view, link_index, wheels = runtime
                try:
                    speeds = view.get_dof_velocities().numpy()[0]
                    pose = view.get_link_transforms().numpy()[0, link_index]
                    x, y, z, w = map(float, pose[3:7])
                    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y*y + z*z))
                    wheel_speeds = {name: float(speeds[i]) for name, i in wheels.items()}
                    if not all(math.isfinite(v) for v in (yaw, *wheel_speeds.values())):
                        raise ValueError("non-finite physics state")
                    row.update(chassis_yaw_rad=yaw, wheel_speed_rad_s=wheel_speeds)
                except Exception as exc:
                    runtime_errors[runtime_backend] = str(exc)
                    runtime = None
                    row["runtime_backend"] = runtime_backend = None
                    print(f"Physics reads stopped. Continuing graph-only capture: {runtime_errors}")
            for key, attr in attrs.items():
                try:
                    row["graph"][key] = read_graph(attr)
                except (RuntimeError, TypeError, ValueError) as exc:
                    row["graph_errors"][key] = str(exc)
            output.write(json.dumps(row, allow_nan=False) + "\n")
            await asyncio.sleep(0.05)
    print(f"Yaw trace saved: {path}")


def report_result(task):
    if not task.cancelled() and (error := task.exception()) is not None:
        print(f"Yaw trace failed: {error}")


def start(path, wall_seconds=90):
    task = asyncio.ensure_future(capture(path, wall_seconds))
    task.add_done_callback(report_result)
    return task
