"""Lossless robot routes and online pedestrian paths for bounded PPO retraining."""
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .provenance import file_sha256

JOURNAL = "training-paths.jsonl.gz"
INDEX = "training-paths.json"
SCHEMA = "drl_baseline.training_paths/2"


def observation_hash(obs):
    digest = hashlib.sha256()
    # Include the storage type and shape so the same byte stream cannot stand for two different
    # input layouts.
    for key in ("lidar", "goal"):
        a = np.ascontiguousarray(obs[key])
        digest.update(f"{key}:{a.dtype}:{a.shape}:".encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


# The index is written last. A compressed file left by an interrupted training run is insufficient
# for exact replay.
def read_index(folder):
    folder = Path(folder)
    index = json.loads((folder / INDEX).read_text())
    if (index["schema"] != SCHEMA or index["sha256"] != file_sha256(folder / JOURNAL)
            or index["physics_hz"] != 60 or index["ticks_per_action"] != 6):
        raise ValueError("Invalid training path journal, checksum or timing")
    return index


def episodes(folder):
    # Decode one episode at a time. Full-budget runs can have millions of pedestrian frames.
    with gzip.open(Path(folder) / JOURNAL, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            row = json.loads(line)
            if row["episode"] != i or not row["steps"]:
                raise ValueError(f"Missing or out-of-order training episode {i}")
            yield row


class TrainingPaths:
    """One bounded buffer per episode. Replay injects paths only, never commands."""

    def __init__(self, backend, folder, actions, seed, replay=None):
        self.backend = backend
        self.crowd = backend.pedestrians
        self.folder = Path(folder)
        self.settings = dict(schema=SCHEMA, physics_hz=60, ticks_per_action=6, seed=int(seed),
                             actions=int(actions), pose_source=backend.pose_source,
                             pedestrians=list(self.crowd.names))
        self.source = None
        self.expected = None
        if replay is not None:
            # Check the simulation cadence, pedestrian ordering and guidance mode before allowing
            # recorded geometry to replace random sampling.
            self.expected = read_index(replay)
            if any(self.expected[k] != v for k, v in self.settings.items()):
                raise ValueError("Training settings differ from the recorded paths")
            self.source = episodes(replay)
        self.total = self.count = self.paths = 0
        self.current = None
        self.reference = None
        # Fix gzip header time so identical path journals also have identical bytes.
        self.stream = io.TextIOWrapper(gzip.GzipFile(self.folder / JOURNAL, "xb", compresslevel=3, mtime=0),
                                       encoding="utf-8", newline="\n")

    def reset(self, route_seed, crowd_seed):
        self._flush()
        if self.total >= self.settings["actions"]:
            # SB3 may reset after a terminal last step. That reset is outside learning.
            return self.backend.reset(seed=route_seed, crowd_seed=crowd_seed)
        self.count += 1
        meta = dict(episode=self.count, route_seed=int(route_seed), crowd_seed=int(crowd_seed))
        if self.source is None:
            result = self.backend.reset(seed=route_seed, crowd_seed=crowd_seed)
        else:
            # RNG draws still occur on replay. The recorded episode must agree with the route and
            # crowd seeds the new run actually drew.
            row = self.reference = next(self.source, None)
            if row is None or any(row[k] != v for k, v in meta.items()):
                raise ValueError(f"Training seed stream or episode count differs at episode {self.count}")
            result = self.backend.start_round(row["robot_start"], row["crowd"], crowd_seed,
                                              row["route"], row["continuations"])
        # Store both the commanded start and the chassis pose after settling. The latter determines
        # the first observation.
        self.current = dict(**meta, route=self.backend.route.tolist(),
                            robot_start=self.backend.round_start(self.backend.route),
                            crowd=self.crowd.snapshot(), reset_observation=observation_hash(result[0]),
                            reset_pose=result[1]["pose"].tolist(), steps=[])
        self.crowd.start_route_capture(ticks=True)
        if self.reference:
            self._compare(self.current, self.reference, skip=("steps",))
        return result

    def _compare(self, actual, expected, skip=()):
        for key in actual:
            if key not in skip and actual[key] != expected[key]:
                raise ValueError(f"Replay differs at episode {self.count}, action {self.total}: {key}")

    def record(self, action, result):
        obs, reward, terminated, truncated, info = result
        self.total += 1
        # Store the action that reached Isaac and the observation after it. The reset observation
        # supplies the missing input for action one.
        ticks = self.crowd.capture_ticks
        if len(ticks) != self.settings["ticks_per_action"]:
            raise ValueError(f"Expected six pedestrian ticks at action {self.total}, got {len(ticks)}")
        # Keep the six little-endian XYZ arrays in tick order. Base64 preserves those bytes in a
        # JSON string.
        raw = b"".join(ticks)
        step = dict(command=np.asarray(action).tolist(), pose=info["pose"].tolist(),
                    observation=observation_hash(obs), crowd=hashlib.sha256(raw).hexdigest(),
                    xyz_f64le=base64.b64encode(raw).decode("ascii"),
                    reward=float(reward), terminated=bool(terminated), truncated=bool(truncated))
        ticks.clear()
        steps = self.current["steps"]
        steps.append(step)
        if self.reference:
            if len(steps) > len(self.reference["steps"]):
                raise ValueError(f"Extra step at action {self.total}")
            self._compare(step, self.reference["steps"][len(steps) - 1])
        if terminated or truncated:
            self._flush()

    def _flush(self):
        if self.current is None:
            return
        row, self.current = self.current, None
        # Each walker may have reached several destinations in one episode. Preserve the actual
        # choices in order.
        row["continuations"] = self.crowd.stop_route_capture()
        if not row["steps"]:
            return
        self.paths += sum(map(len, row["continuations"]))
        self.stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        self.stream.flush()
        if self.reference:
            self._compare(row, self.reference)

    def close(self, complete):
        try:
            if not complete:
                # A partial journal is useful for diagnosis. Preserve the first divergence.
                self.reference = None
            self._flush()
            # The final rollout can stop mid-episode. Its actions still count, and there must be no
            # unconsumed source episode.
            if complete and (self.total != self.settings["actions"] or
                             (self.source is not None and (next(self.source, None) is not None
                              or self.count != self.expected["episodes"]))):
                raise ValueError("Incomplete training path replay")
        finally:
            self.stream.close()
            if self.source is not None:
                self.source.close()
        if complete:
            index = dict(**self.settings, episodes=self.count, continuations=self.paths,
                         sha256=file_sha256(self.folder / JOURNAL))
            (self.folder / INDEX).write_text(json.dumps(index, indent=2) + "\n")


def walk_episode(row, *, check_geometry=True):
    """Yield the initial XYZ array then every verified 60 Hz frame without Isaac."""
    from .hospital_navigation import Pedestrians

    # Only the numerical walker is needed, with no USD bodies or path sampler.
    crowd = Pedestrians.__new__(Pedestrians)
    crowd.positions = np.empty((len(row["crowd"]["positions"]), 3))
    crowd.load_paths(row["crowd"], row["continuations"])
    yield crowd.positions.copy()
    for i, step in enumerate(row["steps"], 1):
        raw = base64.b64decode(step["xyz_f64le"], validate=True)
        if hashlib.sha256(raw).hexdigest() != step["crowd"]:
            raise ValueError(f"Pedestrian checksum mismatch in episode {row['episode']} at action {i}")
        # Reshape without changing the saved precision. The axes are physics tick, pedestrian and
        # Cartesian coordinate.
        frames = np.frombuffer(raw, dtype="<f8").reshape(6, *crowd.positions.shape)
        if check_geometry:
            # Scalar norms can round differently across CPUs. This offline geometry
            # check never substitutes recalculated positions for the recorded bytes.
            for frame in frames:
                crowd.advance(1 / 60)
                if not np.allclose(frame, crowd.positions, rtol=0, atol=1e-9):
                    raise ValueError(f"Pedestrian trace mismatch in episode {row['episode']} at action {i}")
        yield from frames
    if check_geometry and any(next(paths, None) is not None for paths in crowd.frozen_routes):
        raise ValueError("Unused pedestrian paths in recorded episode")


def check_walks(folder):
    """Check all stored walking paths with bounded memory, including the final partial episode."""
    index = read_index(folder)
    count = ticks = continuations = 0
    for row in episodes(folder):
        count += 1
        if len(row["crowd"]["positions"]) != len(index["pedestrians"]):
            raise ValueError("Wrong number of pedestrians")
        # Excluding the initial pose gives six motion samples per decision, including the final
        # partial episode.
        ticks += sum(1 for _ in walk_episode(row)) - 1
        continuations += sum(map(len, row["continuations"]))
    if (count, ticks, continuations) != (index["episodes"], 6 * index["actions"], index["continuations"]):
        raise ValueError("Unexpected episode, tick or continuation count")
    return dict(episodes=count, ticks=ticks, pedestrians=len(index["pedestrians"]), continuations=continuations)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Reconstruct all training walks without starting Isaac")
    parser.add_argument("folder", type=Path)
    print(json.dumps(check_walks(parser.parse_args().folder)))
