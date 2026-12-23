"""Resolve the portable TurtleBot 4 Replicator Agent template for this checkout."""

import argparse
from pathlib import Path

import yaml

TEMPLATE = (
    Path(__file__).resolve().parents[2]
    / "Isaac/pharmarobot-main/simulator/data_generation/config.yaml"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Generated machine-local YAML path")
    args = parser.parse_args()
    configuration = yaml.safe_load(TEMPLATE.read_text())
    ira = configuration["isaacsim.replicator.agent"]
    environment = ira["environment"]
    # Resolve relative names against the template location, even when this command was started
    # elsewhere.
    scene = (TEMPLATE.parent / environment["base_stage_asset_path"]).resolve()
    if not scene.is_file():
        parser.error(f"TurtleBot 4 hospital stage is missing: {scene}")
    environment["base_stage_asset_path"] = str(scene)
    # Give the interactive writer a local destination while preserving the portable YAML used to
    # configure headless pedestrians.
    writer = ira["replicator"]["writers"]["IRABasicWriter"]
    writer["output_dir"] = str((TEMPLATE.parent / writer["output_dir"]).resolve())
    with args.output.open("x") as stream:
        yaml.safe_dump(configuration, stream, sort_keys=False)
    print(args.output)


if __name__ == "__main__":
    main()
