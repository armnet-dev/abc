"""Fit the H16 training transform, then use LeRobot's normal training loop."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_train import train
from lerobot.utils.constants import ACTION, OBS_STATE
from policy import ActuatorDiffusionConfig
from targets import EXECUTE, ActuatorTargets, action_windows


def training_rows(root, *, repo_id):
    sources = json.loads((root / "meta/sources.json").read_text())
    info = json.loads((root / "meta/info.json").read_text())
    data = pq.read_table(
        root / "data",
        columns=["episode_index", "frame_index", "observation.state", "action"],
    )
    if repo_id == "armnet/abc_yam_stack_red_on_green_sim_scripted_v1":
        expected = 10150
        if any(s["seed"] != i + 1 or s["frames"] != 203 for i, s in enumerate(sources)):
            raise ValueError("expected stack seeds 1–50, 203 frames each")
    else:
        raise ValueError(f"unexpected YAM training set: {repo_id}")
    if (info["fps"], len(sources), len(data)) != (20, 50, expected) or len(data) != sum(
        s["frames"] for s in sources
    ):
        raise ValueError(f"expected the 50-episode, 20 Hz export for {repo_id}")
    episodes = []
    offset = 0
    for i, src in enumerate(sources):
        if src["split"] != "train" or src["episode_index"] != i or not src["success"]:
            raise ValueError(f"unexpected training source at episode {i}")
        rows = data.slice(offset, src["frames"])
        np.testing.assert_array_equal(rows["episode_index"].to_numpy(), i)
        np.testing.assert_array_equal(
            rows["frame_index"].to_numpy(), np.arange(len(rows))
        )
        episodes.append(
            tuple(
                np.asarray(rows[key].to_pylist())
                for key in ("observation.state", "action")
            )
        )
        offset += len(rows)
    return episodes


@torch.no_grad()
def smoke_test(cfg, episodes):
    """Test the actual processors and a reloaded checkpoint without taking optimizer steps."""
    cfg.validate()
    ds = make_dataset(cfg)
    if ds.num_episodes != len(episodes) or ds.num_frames != sum(
        len(s) for s, _ in episodes
    ):
        raise ValueError("LeRobot dataset and target fitting split differ")
    policy = make_policy(cfg.policy, ds_meta=ds.meta).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg.policy, dataset_stats=ds.meta.stats
    )
    batch = torch.utils.data.default_collate([ds[0], ds[8]])
    processed = pre(batch)
    for key in (ACTION, OBS_STATE):
        torch.testing.assert_close(processed[key].cpu(), batch[key].cpu())
    torch.testing.assert_close(
        processed[ACTION][:, 1].cpu(),
        torch.tensor(episodes[0][1][[0, 8]], dtype=torch.float32),
    )
    # Compare inference before either loss call: DDIM.add_noise moves its
    # internal alpha schedule to CUDA on the first training forward.
    device = cfg.policy.device
    width = policy.diffusion.config.action_feature.shape[0]
    noise = torch.randn(
        2,
        16,
        width,
        device=device,
        generator=torch.Generator(device=device).manual_seed(1000),
    )
    frame = {k: processed[k][:, -1] for k in cfg.policy.input_features}
    expected = post(policy.select_action(frame.copy(), noise=noise))
    policy.reset()
    repeat = post(policy.select_action(frame.copy(), noise=noise))
    torch.testing.assert_close(repeat, expected, atol=0, rtol=0)
    with TemporaryDirectory() as directory:
        path = Path(directory)
        for item in (policy, pre, post):
            item.save_pretrained(path)
        config = PreTrainedConfig.from_pretrained(path)
        config.pretrained_path = path
        loaded = make_policy(config, ds_meta=ds.meta).eval()
        pre, post = make_pre_post_processors(policy_cfg=config, pretrained_path=path)
        reloaded = pre(batch)
        if list(config.image_features) != list(cfg.policy.image_features):
            raise ValueError("camera order changed on reload")
        for key in config.input_features:
            torch.testing.assert_close(
                reloaded[key],
                processed[key],
                atol=0,
                rtol=0,
                msg=lambda m, key=key: f"{key}: {m}",
            )
        torch.testing.assert_close(
            loaded.state_dict(), policy.state_dict(), atol=0, rtol=0
        )
        torch.testing.assert_close(
            dict(loaded.named_buffers()), dict(policy.named_buffers()), atol=0, rtol=0
        )
        frame = {k: reloaded[k][:, -1] for k in config.input_features}
        actual = post(loaded.select_action(frame, noise=noise))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if not actual.isfinite().all() or len(loaded._queues[ACTION]) != 7:
            raise ValueError("invalid DDIM chunk")
        loss, _ = policy(processed)
        reloaded_loss, _ = loaded(reloaded)
        if not loss.isfinite() or not reloaded_loss.isfinite():
            raise ValueError("nonfinite smoke loss")
        policy.reset()
        loaded.reset()
        warm = policy.select_action(frame.copy(), noise=noise)
        torch.testing.assert_close(
            loaded.select_action(frame.copy(), noise=noise), warm, atol=0, rtol=0
        )
        print(
            "DDIM cold vs warm max difference:",
            (post(warm) - expected).abs().max().item(),
        )
        max_error = 0.0
        for state, action in episodes:
            anchor = torch.as_tensor(state[::8], device=device, dtype=torch.float32)
            windows = torch.as_tensor(
                action_windows(action)[::8], device=device, dtype=torch.float32
            )
            encoded = loaded.encode(windows, anchor)
            decoded = loaded.decode(encoded[:, EXECUTE], anchor).flatten(0, 1)[
                : len(action)
            ]
            error = np.abs(decoded.cpu().numpy()[:, -width:] - action[:, -width:])
            if not np.isfinite(error).all():
                raise ValueError("nonfinite decoded training target")
            max_error = max(max_error, float(error.max()))
        if not np.isfinite(max_error) or max_error > 3e-5:
            raise ValueError(f"training command round trip failed: {max_error}")
        print(
            f"Smoke passed: {len(episodes)} episodes, {width} predicted channels, max error {max_error:g}, "
            f"loss {loss.item():.5f}, seeded DDIM reload matched"
        )


@parser.wrap()
def main(cfg: TrainPipelineConfig, *, smoke=False):
    if not isinstance(cfg.policy, ActuatorDiffusionConfig):
        raise TypeError("expected actuator_diffusion")
    rows = training_rows(Path(cfg.dataset.root), repo_id=cfg.dataset.repo_id)
    if cfg.dataset.episodes is not None:
        raise ValueError("use the full training split")
    episodes = rows
    targets = ActuatorTargets.fit(episodes)
    cfg.policy.state_bounds = targets.state_bounds.tolist()
    cfg.policy.action_bounds = targets.action_bounds.tolist()
    if smoke:
        smoke_test(cfg, episodes)
    else:
        train(cfg)


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    if smoke:
        sys.argv.remove("--smoke")
    main(smoke=smoke)
