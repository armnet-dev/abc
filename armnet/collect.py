"""Capture aligned RGB, qpos and controls in the ABC environment, before LeRobot export."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import stack


def record(seed):
    model = stack.scene(seed)
    if model.opt.timestep != 0.002:
        raise ValueError("expected 2 ms ABC physics")
    rows = []
    with mj.Renderer(model, height=168, width=224) as renderer:

        def capture(data, action):
            views = []
            for camera in stack.CAMERAS:
                renderer.update_scene(data, camera=camera)
                views.append(renderer.render())
            rows.append((data.time, data.qpos.copy(), action.copy(), views))

        result = stack.rollout(model, capture, decimation=25)
    times, qpos, ctrl, views = map(np.asarray, zip(*rows))
    np.testing.assert_allclose(times, np.arange(203) / 20, atol=1e-10)
    if not np.isfinite(qpos).all() or not np.isfinite(ctrl).all():
        raise ValueError(f"nonfinite seed {seed}")
    np.savez(
        f"raw/{seed}.npz",
        time=times,
        qpos=qpos,
        ctrl=ctrl,
        rgb=views,
        cameras=stack.CAMERAS,
    )
    return dict(seed=seed, frames=len(rows), **result)


if __name__ == "__main__":
    Path("raw").mkdir()
    accepted = []
    seed = 1
    with ProcessPoolExecutor(4) as pool, open("raw/attempts.jsonl", "x") as log:
        while len(accepted) < 50 and seed <= 100:
            batch = range(seed, min(101, seed + 50 - len(accepted)))
            for result in pool.map(record, batch):
                print(json.dumps(result), file=log, flush=True)
                if result["success"]:
                    accepted.append(result["seed"])
                print(
                    f"seed {result['seed']}: {result['success']}, {len(accepted)}/50",
                    flush=True,
                )
            seed = batch.stop
    if len(accepted) != 50:
        raise SystemExit("insufficient successful stacks")
