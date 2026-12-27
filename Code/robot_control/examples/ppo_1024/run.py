"""Run one bounded PPO experiment in Isaac Sim's Python interpreter."""
import argparse
import os
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, help="Physical Isaac and PPO GPU index")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="Use explicit cpu only to reproduce older checks")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--pose-source", choices=("ground-truth", "wheel-imu"), default="ground-truth")
    parser.add_argument("--replay-training", type=Path,
                        help="Relearn using a previous example's recorded robot and pedestrian routes")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.gpu < 0 or output.exists():
        parser.error("Use a nonnegative GPU index and a new output directory")
    # Set the numerical libraries' thread limits before importing the simulator and PPO. Thread
    # counts can affect rounding in parallel reductions.
    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "4"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from drl_baseline.train import SCENE, CROWD_CONFIG
    from drl_baseline.compute import check_cuda, select_device
    device = select_device(args.gpu, args.device)
    from isaacsim import SimulationApp

    output.mkdir(parents=True)
    # Give this run its own Kit state so a new simulation does not reuse another run's settings.
    extra = ["--portable-root", str(output / "kit")]
    for ext in ("isaacsim.core.api", "isaacsim.core.prims",
                "omni.anim.navigation.core"):
        extra.extend(["--enable", ext])
    if args.pose_source == "wheel-imu":
        extra.extend(["--enable", "isaacsim.sensors.experimental.physics"])
    app = SimulationApp(dict(headless=True, disable_viewport_updates=True,
                             renderer="MinimalRendering", active_gpu=args.gpu,
                             physics_gpu=args.gpu, multi_gpu=False, extra_args=extra))
    status = 1
    try:
        check_cuda(device)
        from drl_baseline.evaluation_manifest import TARGET_DEADLINE_ACTIONS
        from drl_baseline.isaac_episode import IsaacEpisode
        from experiment import run

        # Use the real populated episode and the full per-target deadline. Only the overall learning
        # budget is shortened.
        backend = IsaacEpisode(SCENE.resolve(), max_steps=TARGET_DEADLINE_ACTIONS, crowd_config=CROWD_CONFIG,
                               pose_source=args.pose_source)
        try:
            run(backend, output, args.replay_training, device=device)
        finally:
            backend.close()
        status = 0
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=status)


if __name__ == "__main__":
    main()
