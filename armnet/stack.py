"""One red-on-green scripted preview using the pinned ABC bimanual YAM model."""

import argparse
import json
import math
import os
from pathlib import Path

import mujoco as mj
import numpy as np

SIDE = 0.05
TABLE = 0.75
DECIMATION = 17
CAMERAS = ("top", "left", "right")
# Six native joint angles and finger travel in metres. Open the fingers so
# the left camera can see the pick between them, independent of the layout.
OBSERVER = [-1.10, 1.42, 0.41, 1.11, 0, 0, 0.042]


def scene(seed, *, dy=0.0):
    path = (
        Path(os.environ.get("ABC_ROOT", Path(__file__).resolve().parents[1]))
        / "abc_sim/models/yam_bimanual_empty.xml"
    )
    spec = mj.MjSpec.from_file(str(path))
    home = spec.keys[0]
    rng = np.random.default_rng(seed)
    for name, x, color in (
        ("red", 0.46, [0.9, 0.04, 0.04, 1]),
        ("green", 0.60, [0.02, 0.8, 0.08, 1]),
    ):
        xy = [x, -0.21 + dy] + rng.uniform(-0.02, 0.02, 2)
        pos = np.r_[xy, TABLE + SIDE / 2]
        cube = spec.worldbody.add_body(name=name, pos=pos)
        cube.add_freejoint(name=name)
        cube.add_geom(
            name=name,
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[SIDE / 2] * 3,
            mass=0.04,
            rgba=color,
        )
        home.qpos = np.r_[home.qpos, pos, 1, 0, 0, 0]
    return spec.compile()


def solve(model, scratch, target, guess):
    """Top-down wrist IK on separate data; the live simulation only receives ctrl."""
    wrist = scratch.body("right_link_6")
    # Wrist +X closes along world Y; +Z points down. Center the long finger pads
    # rather than the nominal grasp site, which is offset from both contact strips.
    rotation = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    origin = target - rotation @ [0, -0.03, 0.125]
    joints = slice(8, 14)
    q = scratch.qpos[joints]
    q[:] = guess
    jac = np.empty((6, model.nv))
    for _ in range(60):
        mj.mj_forward(model, scratch)
        angular = np.cross(wrist.xmat.reshape(3, 3).T, rotation.T).sum(axis=0) / 2
        error = np.r_[origin - wrist.xpos, angular]
        if np.linalg.norm(error) < 1e-6:
            return q.copy()
        mj.mj_jacBody(model, scratch, jac[:3], jac[3:], wrist.id)
        delta = np.linalg.lstsq(jac[:, joints], error, rcond=1e-6)[0]
        q[:] = np.clip(q + np.clip(delta, -0.2, 0.2), *model.jnt_range[joints].T)
    raise ValueError(f"Unreachable wrist target: {target}, residual {error}")


def commands(model, red, green, decimation=DECIMATION):
    """Keep the preview's segment durations to within half a control tick."""
    scratch = mj.MjData(model)
    above = red + [0, 0, 0.13]
    # At the far edge, 130 mm above green saturates right_joint4. Descend
    # slightly during transport, retaining 55 mm clearance over the base cube.
    across = green + [0, 0, 0.105]
    place = green + [0, 0, SIDE + 0.006]
    arm = solve(model, scratch, above, [0.35, 1.6, 1.3, -1.27, 0, 0.35])
    start = model.key_ctrl[0]
    opened = 0.042
    goal = np.r_[OBSERVER, arm, opened]
    for u in ramp(55, decimation):
        yield start + u * (goal - start)
    last, grip = above, opened
    for ticks, target, width in (
        (33, red, opened),
        (10, red, opened),
        (12, red, 0),
        (8, red, 0),
        (34, above, 0),
        (33, across, 0),
        (26, place, 0),
        (10, place, 0),
        (12, place, opened),
        (8, place, opened),
        (27, across, opened),
        (34, across, opened),
    ):
        for u in ramp(ticks, decimation):
            arm = solve(model, scratch, last + u * (target - last), arm)
            yield np.r_[OBSERVER, arm, grip + u * (width - grip)]
        last, grip = target, width


def ramp(preview_ticks, decimation):
    ticks = max(1, round(preview_ticks * DECIMATION / decimation))
    for u in np.arange(1, ticks + 1) / ticks:
        yield u * u * (3 - 2 * u)


class Hold:
    def __init__(self, dt):
        self.required = math.ceil(1 / dt)
        self.ticks = 0

    def update(self, *, supported, clear, settled, offset):
        centered = np.linalg.norm(offset[:2]) <= 0.01 and abs(offset[2] - SIDE) <= 0.003
        self.ticks = (
            self.ticks + 1 if supported and clear and settled and centered else 0
        )
        return self.ticks >= self.required


def contacts(model, data, cube):
    """Body names touching this cube, distinguishing the support plane from world."""
    geom = model.geom(cube).id
    table = model.geom("table_plane").id
    touching = set()
    for contact in data.contact:
        a, b = contact.geom
        if geom in (a, b) and contact.efc_address >= 0:
            other = b if geom == a else a
            touching.add(
                "table" if other == table else model.body(model.geom_bodyid[other]).name
            )
    return touching


def rollout(
    model, record=None, *, decimation=DECIMATION, controller=None, success_interval=None
):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    initial = [data.body(name).xpos.copy() for name in ("red", "green")]
    camera = data.cam("left").xpos.copy()
    stages = {}
    hold = Hold(model.opt.timestep)
    actions = (
        commands(model, *initial, decimation)
        if controller is None
        else controller(data)
    )
    for tick, action in enumerate(actions, 1):
        if record:
            record(data, action)
        data.ctrl[:] = action
        for _ in range(decimation):
            mj.mj_step(model, data)
            # Refresh poses and contacts for the integrated state before scoring.
            mj.mj_forward(model, data)
            red = contacts(model, data, "red")
            green = contacts(model, data, "green")
            offset = data.body("red").xpos - data.body("green").xpos
            grasp = {"right_lf_down", "right_rf_down"} <= red
            if grasp:
                stages.setdefault("grasp", data.time)
                if data.body("red").xpos[2] >= initial[0][2] + SIDE:
                    stages.setdefault("lift", data.time)
                    if np.linalg.norm(offset[:2]) <= 0.015:
                        stages.setdefault("transport", data.time)
            settled = all(
                np.linalg.norm(data.joint(c).qvel[:3]) < 0.01
                and np.linalg.norm(data.joint(c).qvel[3:]) < 0.2
                for c in ("red", "green")
            )
            stable = hold.update(
                supported="green" in red and "table" in green,
                clear=not (red | green) - {"green", "red", "table"},
                settled=settled,
                offset=offset,
            )
            if stable and "transport" in stages:
                stages.setdefault("stack", data.time)
        if (
            success_interval
            and tick % success_interval == 0
            and stable
            and "stack" in stages
        ):
            break
    if data.warning.number.any():
        raise RuntimeError(f"MuJoCo warnings: {data.warning.number}")
    return {
        "success": stable and "stack" in stages,
        "stages": stages,
        "initial": np.array(initial).tolist(),
        "duration_s": data.time,
        "left_camera_travel_m": float(np.linalg.norm(camera - data.cam("left").xpos)),
        "offset_mm": float(1000 * np.linalg.norm(offset[:2])),
        "hold_s": hold.ticks * model.opt.timestep,
    }


def main():
    import imageio.v2 as imageio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model = scene(args.seed)
    fps = 1 / (DECIMATION * model.opt.timestep)
    with (
        mj.Renderer(model, height=336, width=448) as renderer,
        imageio.get_writer(args.out / "stack.mp4", fps=fps, quality=8) as video,
    ):

        def record(data, _action):
            views = []
            for camera in CAMERAS:
                renderer.update_scene(data, camera=camera)
                views.append(renderer.render())
            video.append_data(np.hstack(views))

        result = rollout(model, record)
    report = json.dumps(dict(seed=args.seed, cameras=CAMERAS, **result), indent=2)
    (args.out / "result.json").write_text(report + "\n")
    print(report)
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
