"""Record TurtleBot 4 ROS streams alongside an Isaac Replicator Agent run."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import yaml


def main():
    """Validate recording configuration, preserve provenance, then exec rosbag.

    --dry-run prints the planned command and returns 0 without writing files
    or requiring ros2. A real run creates a unique output directory and replaces
    this process with ros2 bag record, so Ctrl+C reaches the recorder directly.
    This does not launch Isaac, move the robot, align IRA images, check topic
    delivery, or impose a recording duration. Configuration/file errors propagate.
    """
    # Find the default configuration beside this launcher.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=Path(__file__).resolve().parent / 'sensor_recording.yaml')
    parser.add_argument('--dry-run', action='store_true', help='Validate and print without recording')
    args = parser.parse_args()
    # Resolve the IRA configuration relative to the recorder YAML, then read
    # its scene setting. Scene existence is checked on this computer.
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text())
    ira_path = (config_path.parent / config['ira_config']).resolve()
    ira = yaml.safe_load(ira_path.read_text())['isaacsim.replicator.agent']
    scene = (ira_path.parent / ira['environment']['base_stage_asset_path']).resolve()
    if not scene.is_file():
        parser.error(f'IRA scene does not exist on this machine: {scene}')
    # Combine required/optional requests, preserve order and remove duplicates.
    # Absolute topic names are validated, but presence and message delivery are not.
    # Preserve the configured order when a topic occurs in both lists. The bag can only contain
    # messages actually published during the recording.
    topics = list(dict.fromkeys(config['topics'] + config.get('optional_topics', [])))
    if not topics or not all(isinstance(t, str) and t.startswith('/') for t in topics):
        parser.error('Topics must be a nonempty list of absolute ROS topic names')
    # Choose a UTC/microsecond run directory under the configured output root.
    # Use simulation timestamps in rosbag; this alone does not establish alignment.
    root = (config_path.parent / config['output_root']).resolve()
    name = datetime.datetime.now(datetime.timezone.utc).strftime('turtlebot4_%Y%m%dT%H%M%S_%fZ')
    run = root / name
    # Use Isaac's simulation clock for alignment with message headers. The camera writer has a
    # separate output directory.
    command = ['ros2', 'bag', 'record', '--use-sim-time', '-o', str(run / 'rosbag'), *topics]
    # Exit before executable discovery or filesystem writes when only inspecting.
    if args.dry_run:
        print(json.dumps({'scene': str(scene), 'output': str(run), 'command': command}, indent=2))
        return 0
    # Require the sourced ROS CLI before creating any recording artifacts.
    if shutil.which('ros2') is None:
        parser.error('Source /opt/ros/jazzy/setup.bash before recording')
    # Create a new run and copy both YAML inputs for later reproducibility.
    # Existing directories are refused; failures can leave a partial run directory.
    run.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run / 'sensor_recording.yaml')
    shutil.copy2(ira_path, run / 'ira_config.yaml')
    # Record the exact command, scene checksum and environment alongside explicit
    # limits. Status stays starting: this wrapper does not monitor bag completion.
    manifest = {
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'scene': str(scene), 'scene_sha256': hashlib.sha256(scene.read_bytes()).hexdigest(),
        'ros_domain_id': os.environ.get('ROS_DOMAIN_ID', '0 (default)'),
        'command': command, 'requested_topics': topics,
        'status': 'starting',
        'limits': 'Topic requests do not prove delivery. Inspect ros2 bag info after stopping. '
                  'Recorder does not launch IRA or align camera files to bag samples. '
                  'IMU/joint states optional, not established in current scene.'}
    # Persist provenance before handing control to rosbag and flush the location
    # message so it is visible even though exec replaces the Python process.
    manifest_path = run / 'run_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Recording to {run}\nStart the YAML simulation; Ctrl+C closes the bag.', flush=True)
    # exec lets rosbag receive Ctrl+C directly and finalize its metadata normally.
    os.execvp(command[0], command)


# Execute only as a CLI; importing this module does not start a recording.
if __name__ == '__main__':
    raise SystemExit(main())
