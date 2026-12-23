"""Expand the vendored TurtleBot 4 Standard Xacro for the Isaac URDF importer."""

import argparse
from pathlib import Path
import re
import shutil
import tempfile

import xacro


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing both description packages")
    parser.add_argument("output", type=Path, help="Output URDF path")
    args = parser.parse_args()
    source = args.source.resolve()
    packages = ("turtlebot4_description", "irobot_create_description")
    # Resolve package macros in a disposable copy. The imported description packages remain
    # unchanged for provenance.
    with tempfile.TemporaryDirectory(prefix="turtlebot4-xacro-") as temporary:
        root = Path(temporary)
        for package in packages:
            shutil.copytree(source / package / "urdf", root / package / "urdf")
        for path in root.rglob("*.xacro"):
            path.write_text(re.sub(
                r"\$\(find (turtlebot4_description|irobot_create_description|irobot_create_control)\)",
                lambda match: str(root / match[1]),
                path.read_text(),
            ))
        model = xacro.process_file(
            str(root / packages[0] / "urdf/standard/turtlebot4.urdf.xacro"),
            mappings={"gazebo": "classic"},
        )
    # Isaac supplies its own physics, controller and sensor plugins.
    # Isaac supplies physics and wheel actuation, so discard control tags for other simulator
    # backends.
    for tag in ("gazebo", "ros2_control"):
        for element in list(model.getElementsByTagName(tag)):
            element.parentNode.removeChild(element)
    for mesh in model.getElementsByTagName("mesh"):
        uri = mesh.getAttribute("filename")
        if uri.startswith("package://"):
            relative = uri.removeprefix("package://")
            # Resolve meshes against the original persistent source, since the expanded URDF
            # outlives the temporary directory.
            mesh_path = source / relative
            if not mesh_path.is_file():
                raise FileNotFoundError(mesh_path)
            mesh.setAttribute("filename", str(mesh_path))
    args.output.write_text(model.toprettyxml(indent="  "))


if __name__ == "__main__":
    main()
