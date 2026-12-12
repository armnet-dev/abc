"""Manchester permuted-repeat SAC on the frozen 14-channel YAM diffusion policy."""

import math

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
from policy import ActuatorDiffusionPolicy
from sac import SAC, SACConfig
from safetensors.torch import load_file, save_file
from targets import EXECUTE


class Bridge:
    def __init__(self, path):
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_backbone_weights = None  # weights are already in the checkpoint
        self.policy = (
            ActuatorDiffusionPolicy.from_pretrained(path, config=cfg, strict=True)
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        cfg = self.policy.config
        self.keys = [f"observation.images.{c}" for c in ("top", "left", "right")]
        if (list(cfg.image_features), cfg.num_inference_steps, cfg.right_only) != (
            self.keys,
            10,
            False,
        ):
            raise ValueError("expected the frozen three-camera bimanual policy")
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=path
        )

    def frame(self, states, images):
        rgb = torch.from_numpy(images).permute(0, 1, 4, 2, 3).float() / 255
        frame = {key: rgb[:, i] for i, key in enumerate(self.keys)}
        return self.pre({**frame, OBS_STATE: torch.from_numpy(states)})

    @torch.no_grad()
    def encode(self, states, images, tick):
        batch = self.frame(states, images)
        history = {
            OBS_STATE: self.policy.normalize_state(batch[OBS_STATE])[None],
            # Match the native select_action history's contiguous NCHW strides.
            OBS_IMAGES: torch.stack([batch[key] for key in self.keys], dim=1)[
                None
            ].contiguous(),
        }
        cond = self.policy.diffusion._prepare_global_conditioning(history)
        # Manchester appends the current pose in quarter turns and time in 30 s units.
        pose = states[-1].copy()
        pose.reshape(2, 7)[:, :6] /= np.pi / 2
        obs = np.concatenate(
            (cond.flatten().cpu().numpy(), pose, [tick / 20 / 30])
        ).astype(np.float32)
        return obs, cond, batch[OBS_STATE][-1:]

    @torch.no_grad()
    def plan(self, cond, anchor, noise):
        sample = self.policy.diffusion.conditional_sample(
            1,
            global_cond=cond,
            noise=None
            if noise is None
            else torch.from_numpy(noise).to(cond.device)[None],
        )
        targets = self.policy.decode(sample[:, EXECUTE], anchor)
        return self.post(targets)[0].cpu().float().numpy()


class Learner:
    def __init__(self, obs_dim, *, inference=False):
        self.permutation = np.random.default_rng(0).permutation(224)
        config = SACConfig(
            obs_dim=obs_dim, action_dim=14, buffer_size=0 if inference else 200_000
        )
        self.sac = SAC(config, seed=0, device="cuda")
        self.episode = 0
        self.pending = []

    def map_noise(self, action):
        rows = np.repeat((action * 1.5)[None, :], 16, axis=0)
        noise = rows.ravel()[self.permutation].reshape(16, 14)
        return noise * (math.sqrt(224) / (float(np.linalg.norm(noise)) + 1e-8))

    def export(self, path):
        tensors = {
            key: value.cpu() for key, value in self.sac.actor.state_dict().items()
        }
        tensors["permutation"] = torch.from_numpy(self.permutation).long()
        save_file(tensors, path)

    @classmethod
    def from_actor(cls, path):
        """Inference weights only. Never deserialize a training checkpoint."""
        weights = load_file(path)
        permutation = weights.pop("permutation").numpy()
        if permutation.dtype != np.int64 or not np.array_equal(
            np.sort(permutation), np.arange(224)
        ):
            raise ValueError("invalid permuted-repeat mapping")
        agent = cls(weights["net.0.weight"].shape[1], inference=True)
        agent.sac.actor.load_state_dict(weights, strict=True)
        agent.permutation = permutation
        return agent

    def choose(self, obs, train):
        if train and not self.sac.buffer.capacity:
            raise ValueError("exported actors are inference-only")
        action = self.sac.act(obs, std_scale=1.0 if train else 0.0)
        if train:
            self.pending.append({"obs": obs, "action": action})
        return self.map_noise(action)

    def finish(self, final_obs, success, train):
        if not train:
            if self.pending:
                raise ValueError("unfinished training episode")
            return {}
        self.episode += 1
        rows = self.pending
        for i, row in enumerate(rows):
            nxt = rows[i + 1]["obs"] if i + 1 < len(rows) else final_obs
            done = success and i == len(rows) - 1
            self.sac.buffer.add(
                row["obs"], row["action"], 0.0 if done else -1.0, nxt, done
            )
        self.pending = []
        stats = {}
        if self.episode >= 2 and self.sac.buffer.size >= 8:
            for _ in range(4 * len(rows)):
                stats = self.sac.update()
                if not np.isfinite(list(stats.values())).all():
                    raise FloatingPointError(stats)
        return {
            "episode": self.episode,
            "transitions": self.sac.buffer.size,
            "updates": self.sac.steps,
            "stats": stats,
        }
