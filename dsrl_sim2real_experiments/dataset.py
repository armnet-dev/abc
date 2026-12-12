"""Build and check the public LeRobot v3 data from private ABC recordings."""

import json
from pathlib import Path

import numpy as np

REPO = "armnet/abc_yam_stack_red_on_green_sim_scripted_v1"
TASK = "Stack the red cube on the green cube."
CAMERAS = ("top", "left", "right")
ROOT = Path("release")


def policy_rows(qpos, ctrl):
    """ABC state uses the driven left finger of each arm, not its coupled partner."""
    if qpos.shape != (len(ctrl), 30) or ctrl.shape != (len(ctrl), 14):
        raise ValueError("expected aligned ABC qpos and control arrays")
    state = qpos[:, np.r_[0:7, 8:15]]
    action = ctrl.copy()
    for rows in (state, action):
        rows[:, [6, 13]] = np.clip(rows[:, [6, 13]] / 0.0475, 0, 1)
    return state.astype(np.float32), action.astype(np.float32)


def sources():
    attempts = [
        json.loads(line) for line in Path("raw/attempts.jsonl").read_text().splitlines()
    ]
    if [r["seed"] for r in attempts] != list(range(1, len(attempts) + 1)):
        raise ValueError("missing or repeated reset seeds")
    selected = [r for r in attempts if r["success"]]
    if len(selected) != 50:
        raise ValueError("expected 50 successful recordings")
    for i, r in enumerate(selected):
        if (
            r["frames"] != 203
            or r["hold_s"] < 1
            or r["offset_mm"] > 10
            or list(r["stages"]) != ["grasp", "lift", "transport", "stack"]
        ):
            raise ValueError(f"invalid outcome: {r}")
        yield {
            "episode_index": i,
            "split": "train",
            "seed": r["seed"],
            "frames": 203,
            "success": True,
        }


def export():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    names = [
        f"{arm}_{joint}"
        for arm in ("left", "right")
        for joint in (
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "gripper",
        )
    ]
    features = {
        key: {"dtype": "float32", "shape": (14,), "names": names}
        for key in ("observation.state", "action")
    }
    for cam in CAMERAS:
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": (168, 224, 3),
            "names": ["height", "width", "channels"],
        }
    manifest = list(sources())
    ds = LeRobotDataset.create(
        repo_id=REPO,
        root=ROOT,
        fps=20,
        features=features,
        robot_type="bi_yam",
        vcodec="h264",
        streaming_encoding=True,
        encoder_threads=2,
    )
    for row in manifest:
        with np.load(f"raw/{row['seed']}.npz") as raw:
            np.testing.assert_array_equal(raw["cameras"], CAMERAS)
            state, action = policy_rows(raw["qpos"], raw["ctrl"])
            for s, a, rgb in zip(state, action, raw["rgb"], strict=True):
                frame = {
                    f"observation.images.{c}": view
                    for c, view in zip(CAMERAS, rgb, strict=True)
                }
                ds.add_frame(
                    {**frame, "observation.state": s, "action": a, "task": TASK}
                )
        ds.save_episode()
        print(f"Saved seed {row['seed']}", flush=True)
    ds.finalize()
    (ROOT / "meta/sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


def audit():
    import av
    import pyarrow.parquet as pq
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(REPO, root=ROOT, video_backend="pyav")
    manifest = list(sources())
    if json.loads((ROOT / "meta/sources.json").read_text()) != manifest:
        raise ValueError("source mismatch")
    if (ds.num_episodes, ds.num_frames, ds.fps) != (50, 10150, 20):
        raise ValueError("incorrect LeRobot dataset size or rate")
    data = pq.read_table(ROOT / "data")
    np.testing.assert_array_equal(data["index"].to_numpy(), np.arange(ds.num_frames))
    np.testing.assert_array_equal(data["task_index"].to_numpy(), 0)
    streams = []
    for cam in CAMERAS:
        (path,) = (ROOT / f"videos/observation.images.{cam}").glob("*/*.mp4")
        streams.append(av.open(str(path)))
    videos = [s.decode(video=0) for s in streams]
    worst = 0.0
    for row in manifest:
        i = row["episode_index"]
        start = i * 203
        rows = data.slice(start, 203)
        np.testing.assert_array_equal(rows["episode_index"].to_numpy(), i)
        np.testing.assert_array_equal(rows["frame_index"].to_numpy(), np.arange(203))
        if ds[start]["task"] != TASK:
            raise ValueError("wrong task text")
        with np.load(f"raw/{row['seed']}.npz") as raw:
            np.testing.assert_allclose(
                rows["timestamp"].to_numpy(), raw["time"], atol=1e-6
            )
            q, u = raw["qpos"], raw["ctrl"]
            for key, reference in (
                ("observation.state", np.hstack([q[:, :7], q[:, 8:15]])),
                ("action", u),
            ):
                reference[:, 6::7] = (reference[:, 6::7] / 0.0475).clip(0, 1)
                np.testing.assert_array_equal(
                    rows[key].to_pylist(), reference.astype(np.float32)
                )
            for j, expected in enumerate(raw["rgb"]):
                for decoder, rgb in zip(videos, expected, strict=True):
                    frame = next(decoder)
                    if abs(frame.time - (start + j) / 20) > 0.001:
                        raise ValueError(f"video timing error: {i}/{j} at {frame.time}")
                    error = np.abs(
                        frame.to_ndarray(format="rgb24").astype(np.int16) - rgb
                    ).mean()
                    worst = max(worst, error)
                    if error > 5:
                        raise ValueError(f"image mismatch: {i}/{j}, MAE {error}")
    for decoder, stream in zip(videos, streams, strict=True):
        if next(decoder, None) is not None:
            raise ValueError("unexpected trailing video frames")
        stream.close()
    print(
        f"Verified 50 episodes, 10150 aligned pairs, 30450 RGB frames; worst MAE {worst:.3f}/255"
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--audit-only"]:
        export()
    audit()
