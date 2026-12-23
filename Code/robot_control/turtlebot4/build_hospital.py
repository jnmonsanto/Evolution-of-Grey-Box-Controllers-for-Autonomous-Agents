"""Author the TurtleBot 4 hospital scene using Isaac Sim 6.0.1 Python."""

import argparse
import os
import sys
from pathlib import Path

from isaacsim import SimulationApp

# Support direct invocation through Isaac's python.sh from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drl_baseline.meng_lidar import FAR_M, NEAR_M, RAYS, SCAN_HZ

SIM = Path(__file__).resolve().parents[2] / "Isaac/pharmarobot-main/simulator"
BRINGUP = SIM / "bringup"
TB4 = BRINGUP / "TurtleBot4"
ASSETS = SIM / "robots/TurtleBot4"
ROBOT = "/root/hospital/turtlebot4"
BASE = f"{ROBOT}/Geometry/base_link"
CAMERA = f"{BASE}/shell_link/oakd_camera_bracket/oakd_link/oakd_rgb_camera_frame/oakd_rgb_camera_optical_frame/Camera"
LIDAR = f"{BASE}/shell_link/rplidar_link/Scan"
PREFIX = "/turtlebot4"


# These four graphs serve the interactive ROS workflow. The headless episode masks the same graph
# paths in its temporary USD layer and controls physics directly.
def add_graphs():
    import omni.graph.core as og

    keys = og.Controller.Keys
    core = "isaacsim.core.nodes."
    ros = "isaacsim.ros2.bridge."
    tick = ("Tick", "omni.graph.action.OnPlaybackTick")

    def graph(name, nodes, config, connections):
        # Bind every ROS node in the graph to one context using the operator's ROS domain.
        publishers_and_subscribers = [node for node, kind in nodes if kind.startswith(ros)]
        nodes = [*nodes, ("Context", ros + "ROS2Context")]
        config = [*config, ("Context.inputs:useDomainIDEnvVar", True)]
        connections = [*connections, *(
            ("Context.outputs:context", f"{node}.inputs:context")
            for node in publishers_and_subscribers
        )]
        og.Controller.edit(
            {"graph_path": f"/root/TurtleBot4_{name}", "evaluator_name": "execution"},
            {keys.CREATE_NODES: nodes, keys.SET_VALUES: config, keys.CONNECT: connections},
        )

    # Use the same wheel radius, axle spacing and left/right ordering as IsaacEpisode._drive(). A
    # Twist supplies forward speed and yaw rate.
    graph("Drive", [
        tick, ("Twist", ros + "ROS2SubscribeTwist"),
        ("Linear", "omni.graph.nodes.BreakVector3"),
        ("Angular", "omni.graph.nodes.BreakVector3"),
        ("Differential", "isaacsim.robot.wheeled_robots.DifferentialController"),
        ("Wheels", core + "IsaacArticulationController"),
    ], [
        ("Twist.inputs:topicName", f"{PREFIX}/cmd_vel"),
        ("Differential.inputs:wheelRadius", 0.03575),
        ("Differential.inputs:wheelDistance", 0.233),
        ("Wheels.inputs:targetPrim", [BASE]),
        ("Wheels.inputs:jointNames", ["left_wheel_joint", "right_wheel_joint"]),
    ], [
        ("Tick.outputs:tick", "Twist.inputs:execIn"),
        ("Twist.outputs:execOut", "Differential.inputs:execIn"),
        ("Twist.outputs:linearVelocity", "Linear.inputs:tuple"),
        ("Twist.outputs:angularVelocity", "Angular.inputs:tuple"),
        ("Linear.outputs:x", "Differential.inputs:linearVelocity"),
        ("Angular.outputs:z", "Differential.inputs:angularVelocity"),
        ("Twist.outputs:execOut", "Wheels.inputs:execIn"),
        ("Differential.outputs:velocityCommand", "Wheels.inputs:velocityCommand"),
    ])

    # Derive odometry and the odom-to-base transform from one chassis state and simulation clock to
    # keep their timestamps comparable.
    graph("State", [
        tick, ("Time", core + "IsaacReadSimulationTime"),
        ("Clock", ros + "ROS2PublishClock"), ("Compute", core + "IsaacComputeOdometry"),
        ("Odom", ros + "ROS2PublishOdometry"), ("Transform", ros + "ROS2PublishRawTransformTree"),
    ], [
        ("Compute.inputs:chassisPrim", [BASE]),
        ("Odom.inputs:topicName", f"{PREFIX}/odom"),
        ("Odom.inputs:odomFrameId", "turtlebot4_odom"),
        ("Odom.inputs:chassisFrameId", "turtlebot4_base_link"),
        ("Transform.inputs:parentFrameId", "turtlebot4_odom"),
        ("Transform.inputs:childFrameId", "turtlebot4_base_link"),
    ], [
        ("Tick.outputs:tick", "Clock.inputs:execIn"),
        ("Tick.outputs:tick", "Compute.inputs:execIn"),
        ("Time.outputs:simulationTime", "Clock.inputs:timeStamp"),
        ("Compute.outputs:execOut", "Odom.inputs:execIn"),
        ("Compute.outputs:execOut", "Transform.inputs:execIn"),
        ("Time.outputs:simulationTime", "Odom.inputs:timeStamp"),
        ("Time.outputs:simulationTime", "Transform.inputs:timeStamp"),
        ("Compute.outputs:orientation", "Odom.inputs:orientation"),
        ("Compute.outputs:orientation", "Transform.inputs:rotation"),
        ("Compute.outputs:position", "Odom.inputs:position"),
        ("Compute.outputs:position", "Transform.inputs:translation"),
        ("Compute.outputs:linearVelocity", "Odom.inputs:linearVelocity"),
        ("Compute.outputs:angularVelocity", "Odom.inputs:angularVelocity"),
    ])

    # RGB, depth and calibration share the camera render product. The RTX laser uses its own product
    # and frame.
    for name, prim, resolution, publishers in (
        ("Camera", CAMERA, (640, 480), [
            ("Color", "ROS2CameraHelper", "rgb", "rgb", "turtlebot4_camera_optical"),
            ("Depth", "ROS2CameraHelper", "depth", "depth", "turtlebot4_camera_optical"),
            ("Info", "ROS2CameraInfoHelper", None, "camera_info", "turtlebot4_camera_optical"),
        ]),
        ("Lidar", LIDAR, (1, 1), [
            ("Scan", "ROS2RtxLidarHelper", "laser_scan", "scan", "turtlebot4_laser"),
        ]),
    ):
        nodes = [tick, ("Render", core + "IsaacCreateRenderProduct")]
        config = [
            ("Render.inputs:cameraPrim", [prim]),
            ("Render.inputs:width", resolution[0]), ("Render.inputs:height", resolution[1]),
        ]
        edges = [("Tick.outputs:tick", "Render.inputs:execIn")]
        for node, kind, data_type, topic, frame in publishers:
            nodes.append((node, ros + kind))
            config.extend([
                (f"{node}.inputs:topicName", f"{PREFIX}/{topic}"),
                (f"{node}.inputs:frameId", frame),
            ])
            if data_type is not None:
                config.append((f"{node}.inputs:type", data_type))
            edges.extend([
                ("Render.outputs:execOut", f"{node}.inputs:execIn"),
                ("Render.outputs:renderProductPath", f"{node}.inputs:renderProductPath"),
            ])
        graph(name, nodes, config, edges)


def add_overview_camera(stage):
    """Frame the spawn for operators without using the robot's RGB-D camera."""
    from pxr import Gf, Usd, UsdGeom

    robot = UsdGeom.Xformable(stage.GetPrimAtPath(ROBOT))
    origin = robot.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    position = origin + Gf.Vec3d(0.6, -0.65, 0.55)
    target = origin + Gf.Vec3d(0, 0, 0.13)
    view = Gf.Matrix4d().SetLookAt(position, target, Gf.Vec3d(0, 0, 1))
    camera = UsdGeom.Camera.Define(stage, "/root/TurtleBot4Overview")
    # SetLookAt returns a viewing transformation. A camera prim needs its inverse to give its
    # position and orientation in the world.
    camera.AddTransformOp().Set(view.GetInverse())
    camera.CreateFocalLengthAttr(14.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 500.0))
    stage.SetMetadataByDictKey("customLayerData", "cameraSettings:boundCamera", str(camera.GetPath()))
    stage.SetMetadataByDictKey("customLayerData", "cameraSettings:Perspective:position", position)
    stage.SetMetadataByDictKey("customLayerData", "cameraSettings:Perspective:target", target)


def export_embedded_scene(stage, hospital, output, lidar_asset=None):
    """Bake the robot and sensor into the scene, retaining the hospital reference."""
    from pxr import Sdf, Usd

    session = Sdf.Layer.CreateAnonymous()
    composed = Usd.Stage.Open(stage.GetRootLayer(), session)
    with Usd.EditContext(composed, session):
        # Flatten only the local scene and robot. Resolve the environment separately.
        composed.GetPrimAtPath("/root/hospital").GetReferences().SetReferences([])
        if lidar_asset is not None:
            composed.GetPrimAtPath(LIDAR).GetReferences().SetReferences([
                Sdf.Reference(str(lidar_asset)),
            ])
    if not composed.GetPrimAtPath(LIDAR).GetAttribute("omni:sensor:Core:scanRateBaseHz").HasAuthoredValueOpinion():
        raise RuntimeError("Could not resolve the RTX LiDAR configuration for embedding")
    flattened = composed.Flatten(addSourceFileComment=False)
    flattened.customLayerData = stage.GetRootLayer().customLayerData
    environment = flattened.GetPrimAtPath("/root/hospital")
    # Keep the hospital external to avoid duplicating its assets. Resolve its relative path from the
    # saved scene's directory.
    environment.referenceList.prependedItems = [
        Sdf.Reference(os.path.relpath(hospital, output.parent), Sdf.Path("/World/hospital")),
    ]
    if not flattened.Export(str(output)):
        raise RuntimeError(f"Could not export {output}")


def build_hospital(output):
    import omni.kit.commands
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics

    hospital = SIM / "enviroments/Default_Hospital/Default_Hospital.usd"
    model = ASSETS / "model/dissertation-tb4/dissertation-tb4.usda"
    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    layer = stage.GetRootLayer()
    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # Use metres, a vertical Z axis and the same 60 Hz time base as the headless episode.
    stage.SetTimeCodesPerSecond(60)
    physics = UsdPhysics.Scene.Define(stage, "/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    UsdLux.DomeLight.Define(stage, "/root/AmbientLight").CreateIntensityAttr(1.0)
    environment = UsdGeom.Xform.Define(stage, "/root/hospital")
    environment.GetPrim().GetReferences().AddReference(str(hospital), "/World/hospital")

    robot = UsdGeom.Xform.Define(stage, ROBOT)
    robot.GetPrim().GetReferences().AddReference(str(model))
    robot.AddTranslateOp().Set(Gf.Vec3d(0.02789962933215319, 0, 0.02))
    for path in (BASE, str(Path(CAMERA).parent), str(Path(LIDAR).parent)):
        if not stage.GetPrimAtPath(path):
            raise RuntimeError(f"Missing imported TurtleBot 4 mount: {path}")

    camera = UsdGeom.Camera.Define(stage, CAMERA)
    camera.AddRotateXOp().Set(180.0)  # optical +Z forward becomes USD camera -Z
    camera.CreateHorizontalApertureAttr(20.955)
    camera.CreateVerticalApertureAttr(15.71625)
    camera.CreateFocalLengthAttr(15.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 20.0))
    success, lidar = omni.kit.commands.execute(
        "IsaacSensorCreateRtxLidar", path=LIDAR, parent=None,
        config="Example_Rotary_2D", translation=Gf.Vec3d(0, 0, 0.025),
        orientation=Gf.Quatd(1, 0, 0, 0),
    )
    if not success or not lidar:
        raise RuntimeError("Could not author the Isaac 2D RTX LiDAR")
    # A sweep has 360 directions. At 10 sweeps per second the firing and report rates are 3,600 per
    # second, distinct from the scan rate.
    for attribute, value in (
        ("Core:nearRangeM", NEAR_M), ("Core:farRangeM", FAR_M),
        ("Core:scanRateBaseHz", SCAN_HZ), ("tickRate", float(SCAN_HZ)),
        ("Core:patternFiringRateHz", RAYS * SCAN_HZ),
        ("Core:reportRateBaseHz", RAYS * SCAN_HZ),
    ):
        lidar.GetAttribute(f"omni:sensor:{attribute}").Set(value)

    add_graphs()
    add_overview_camera(stage)
    # Exclude the viewport's transient render product and camera settings.
    with Sdf.ChangeBlock():
        for name in ("Render", "OmniverseKit_Persp"):
            if layer.GetPrimAtPath(f"/{name}"):
                edit = Sdf.BatchNamespaceEdit()
                edit.Add(f"/{name}", Sdf.Path.emptyPath)
                layer.Apply(edit)
    export_embedded_scene(stage, hospital, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TB4 / "turtlebot4_hospital.usda")
    parser.add_argument("--portable-root", type=Path, required=True)
    args = parser.parse_args()
    # Build a separate candidate for review. Existing scenes may already be referenced by locked
    # evaluation manifests.
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}; choose a new output path")
    app = SimulationApp({
        "headless": True,
        "disable_viewport_updates": True,
        "renderer": "MinimalRendering",
        "extra_args": ["--portable-root", str(args.portable_root.resolve())],
    })
    try:
        import omni.kit.app

        manager = omni.kit.app.get_app().get_extension_manager()
        for extension in (
            "isaacsim.ros2.bridge", "isaacsim.sensors.rtx",
            "isaacsim.robot.wheeled_robots.nodes", "omni.graph.nodes",
        ):
            manager.set_extension_enabled_immediate(extension, True)
        build_hospital(args.output.resolve())
        print(f"Exported TurtleBot 4 hospital scene to {args.output}", flush=True)
    finally:
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
