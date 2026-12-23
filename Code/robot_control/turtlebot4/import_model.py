"""Convert the expanded TurtleBot 4 URDF with the Isaac Sim 6.0.1 importer."""

import argparse
from pathlib import Path

from isaacsim import SimulationApp


def align_bumper_visual(model_path: Path) -> None:
    """Align the imported Create 3 bumper render mesh with its forward collider."""
    from pxr import Gf, Sdf

    layer = Sdf.Layer.FindOrOpen(str(model_path.parent / "payloads" / "base.usda"))
    paths = []
    layer.Traverse(Sdf.Path.absoluteRootPath, paths.append)
    # Require exactly one matching visual. The correction rotates the render mesh only, preserving
    # the bumper collision shape.
    visual_path, = (
        path for path in paths
        if path.IsPrimPath() and path.name == "bumper_visual" and path.GetParentPath().name == "bumper"
    )
    orientation = layer.GetAttributeAtPath(visual_path.AppendProperty("xformOp:orient"))
    orientation.default = Gf.Quatd(0.5, Gf.Vec3d(0.5, 0.5, 0.5))
    layer.Save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--portable-root", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    app = SimulationApp({
        "headless": True,
        "disable_viewport_updates": True,
        "renderer": "MinimalRendering",
        "extra_args": ["--portable-root", str(args.portable_root.resolve())],
    })
    try:
        import omni.kit.app

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        # Leave the base free to move. A velocity drive with zero position stiffness lets each wheel
        # rotate continuously under the differential controller.
        wheel_pattern = ".*wheel_joint"
        config = URDFImporterConfig(
            urdf_path=str(args.urdf.resolve()),
            usd_path=str(args.output_dir.resolve()),
            fix_base=False,
            joint_drive_type="force",
            joint_target_type={wheel_pattern: "velocity"},
            override_joint_stiffness={wheel_pattern: 0.0},
            override_joint_damping={wheel_pattern: 1.0},
        )
        model_path = Path(URDFImporter(config).import_urdf())
        align_bumper_visual(model_path)
        print(model_path, flush=True)
    finally:
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
