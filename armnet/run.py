"""Evaluate frozen BC or DSRL, or train a new noise actor from full resets."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import stack
import torch
from dataset import policy_rows
from dsrl import Bridge, Learner

CHUNK = 8
TICKS = 240


def cases():
    return [
        {"group": group, "seed": start + i, "noise": noise + i, "dy": dy}
        for group, start, count, noise, dy in (
            ("seen", 1, 50, 10000, 0.0),
            ("unseen", 101, 10, 20000, 0.0),
            ("shifted", 101, 10, 20000, -0.045),
        )
        for i in range(count)
    ]


def views(renderer, data):
    rgb = []
    for camera in stack.CAMERAS:
        renderer.update_scene(data, camera=camera)
        rgb.append(renderer.render())
    return np.stack(rgb)


def observe(renderer, data):
    state, _ = policy_rows(data.qpos[None], data.ctrl[None])
    return state[0], views(renderer, data)


def video(model, states, path):
    data = mj.MjData(model)
    with (
        mj.Renderer(model, 336, 448) as renderer,
        imageio.get_writer(path, fps=20, quality=8) as writer,
    ):
        for qpos in states:
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            writer.append_data(np.hstack(views(renderer, data)))


def episode(bridge, agent, case, *, train=False, archive=None, record=False):
    model = stack.scene(case["seed"], dy=case["dy"])
    actions, states = [], []
    clipped = 0
    live = previous = None
    if agent is None:
        torch.manual_seed(case["noise"])

    def decision(tick):
        current = observe(renderer, live)
        history = [
            np.stack(pair) for pair in zip(previous or current, current, strict=True)
        ]
        return bridge.encode(*history, tick)

    def controller(data):
        nonlocal live, previous, clipped
        live = data
        for tick in range(0, TICKS, CHUNK):
            obs, condition, anchor = decision(tick)
            noise = None if agent is None else agent.choose(obs, train)
            chunk = bridge.plan(condition, anchor, noise).astype(float)
            if chunk.shape != (CHUNK, 14) or not np.isfinite(chunk).all():
                raise ValueError("invalid action chunk")
            chunk[:, [6, 13]] *= 0.0475
            targets = np.clip(chunk, *model.actuator_ctrlrange.T)
            clipped += int(np.count_nonzero(chunk != targets))
            for i, target in enumerate(targets):
                # The next decision needs the last two ticks, not the last two chunks.
                if i == CHUNK - 1:
                    previous = observe(renderer, data)
                states.append(data.qpos.copy())
                actions.append(target)
                yield target

    with mj.Renderer(model, 168, 224) as renderer:
        result = stack.rollout(
            model,
            decimation=25,
            controller=controller,
            success_interval=CHUNK if train else None,
        )
        if train:
            final_obs, _, _ = decision(len(actions))
            result.update(agent.finish(final_obs, result["success"], train=True))
    if archive:
        np.savez(archive, qpos=states, ctrl=actions)
        if record:
            video(model, states, archive.with_suffix(".mp4"))
    return {**case, **result, "clipped": clipped}


def train_actor(bridge, out, episodes):
    agent = Learner(427)
    with (
        (out / "training.jsonl").open("x") as log,
        (out / "validation.jsonl").open("x") as val,
    ):
        for ep in range(1, episodes + 1):
            row = episode(bridge, agent, {"seed": 1000 + ep, "dy": 0.0}, train=True)
            print(json.dumps(row), file=log, flush=True)
            print(ep, row["updates"], list(row["stages"]), row["success"], flush=True)
            if ep % 25 == 0 or ep == episodes:
                agent.export(out / f"actor_{ep:03}.safetensors")
                results = [
                    episode(bridge, agent, {"episode": ep, "seed": seed, "dy": 0.0})
                    for seed in range(201, 211)
                ]
                for result in results:
                    print(json.dumps(result), file=val, flush=True)
                print(
                    "validation",
                    ep,
                    sum(r["success"] for r in results),
                    "/ 10",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bc", "dsrl", "train"), default="dsrl")
    parser.add_argument("--bc", type=Path, default=Path("checkpoints/bc"))
    parser.add_argument(
        "--actor", type=Path, default=Path("checkpoints/actor.safetensors")
    )
    parser.add_argument(
        "--episodes", type=int, default=100, help="Training budget only"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--suite", action="store_true", help="All 70 evaluation layouts"
    )
    selection.add_argument(
        "--seed", type=int, default=103, help="One standard reset with a video"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train" and (args.suite or args.episodes < 1):
        parser.error("training requires a positive episode count and no --suite")
    bridge = Bridge(args.bc)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode == "train":
        train_actor(bridge, args.out, args.episodes)
        return
    agent = Learner.from_actor(args.actor) if args.mode == "dsrl" else None
    jobs = (
        cases()
        if args.suite
        else [
            next(
                (c for c in cases() if c["seed"] == args.seed),
                {"seed": args.seed, "group": "single", "noise": 0, "dy": 0.0},
            )
        ]
    )
    results = []
    with (args.out / "results.jsonl").open("x") as log:
        for case in jobs:
            if agent is not None:
                case["noise"] = None
            path = args.out / f"{case['group']}_{case['seed']}.npz"
            result = episode(bridge, agent, case, archive=path, record=not args.suite)
            results.append(result)
            print(json.dumps(result), file=log, flush=True)
            print(
                case["group"],
                case["seed"],
                result["stages"],
                result["success"],
                flush=True,
            )
    for group in sorted({r["group"] for r in results}):
        subset = [r for r in results if r["group"] == group]
        print(
            group, "stable stacks:", sum(r["success"] for r in subset), "/", len(subset)
        )


if __name__ == "__main__":
    main()
