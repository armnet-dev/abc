"""Soft Actor-Critic (SAC) learner for diffusion noise steering."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LOG_STD_MIN = -5.0
LOG_STD_MAX = 1.0


@dataclass(frozen=True)
class SACConfig:
    obs_dim: int
    action_dim: int
    hidden: tuple[int, ...] = (256, 256)
    gamma: float = 0.97
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    init_alpha: float = 0.05
    target_entropy: float | None = None
    batch_size: int = 128
    buffer_size: int = 200_000
    grad_clip_norm: float = 10.0
    q_target_max: float | None = 0.0


def _mlp(inputs: int, hidden: tuple[int, ...], outputs: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = inputs
    for h in hidden:
        layers.extend([nn.Linear(width, h), nn.LayerNorm(h), nn.ReLU()])
        width = h
    layers.append(nn.Linear(width, outputs))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Tanh-squashed Gaussian actor initialized near zero action with small spread."""

    def __init__(self, config: SACConfig) -> None:
        super().__init__()
        self.config = config
        self.net = _mlp(config.obs_dim, config.hidden, 2 * config.action_dim)
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[config.action_dim :] = -1.5

    def forward(
        self,
        obs: torch.Tensor,
        *,
        deterministic: bool = False,
        std_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        if deterministic or std_scale <= 0.0:
            return torch.tanh(mean), None
        scaled_log_std = log_std + math.log(std_scale)
        std = scaled_log_std.exp()
        eps = torch.randn_like(mean)
        pre = mean + std * eps
        action = torch.tanh(pre)
        gaussian = -0.5 * eps.pow(2) - scaled_log_std - 0.5 * math.log(2.0 * math.pi)
        jacobian = 2.0 * (math.log(2.0) - pre - F.softplus(-2.0 * pre))
        log_prob = (gaussian - jacobian).sum(dim=-1)
        return action, log_prob


class Critics(nn.Module):
    def __init__(self, config: SACConfig) -> None:
        super().__init__()
        in_dim = config.obs_dim + config.action_dim
        self.q1 = _mlp(in_dim, config.hidden, 1)
        self.q2 = _mlp(in_dim, config.hidden, 1)

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat((obs, action), dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class ReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, capacity: int) -> None:
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.capacity = capacity
        self._index = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        i = self._index
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i] = float(reward)
        self.next_obs[i] = next_obs
        self.done[i] = 1.0 if done else 0.0
        self._index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator, device: torch.device
    ) -> dict[str, torch.Tensor]:
        if self.size == 0:
            raise RuntimeError("cannot sample from an empty replay buffer")
        indices = rng.integers(0, self.size, size=batch_size)
        return {
            "obs": torch.from_numpy(self.obs[indices].copy()).to(device),
            "action": torch.from_numpy(self.action[indices].copy()).to(device),
            "reward": torch.from_numpy(self.reward[indices].copy()).to(device),
            "next_obs": torch.from_numpy(self.next_obs[indices].copy()).to(device),
            "done": torch.from_numpy(self.done[indices].copy()).to(device),
        }


class SAC:
    """In-process GPU/CPU Soft Actor-Critic learner for workstation DSRL."""

    def __init__(
        self,
        config: SACConfig,
        *,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        torch.manual_seed(seed)
        self.config = config
        self.device = torch.device(device)
        self.actor = Actor(config).to(self.device)
        self.critics = Critics(config).to(self.device)
        self.target = copy.deepcopy(self.critics).requires_grad_(False)
        self.log_alpha = torch.tensor(
            math.log(config.init_alpha),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        self.target_entropy = (
            -float(config.action_dim)
            if config.target_entropy is None
            else float(config.target_entropy)
        )
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_opt = torch.optim.Adam(
            self.critics.parameters(), lr=config.critic_lr
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)
        self.buffer = ReplayBuffer(
            config.obs_dim, config.action_dim, config.buffer_size
        )
        self.rng = np.random.default_rng(seed)
        self.steps = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, *, std_scale: float = 1.0) -> np.ndarray:
        was_training = self.actor.training
        self.actor.eval()
        try:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)[None]
            action, _ = self.actor(
                obs_t,
                deterministic=std_scale <= 0.0,
                std_scale=std_scale,
            )
            return action[0].detach().cpu().numpy().astype(np.float32)
        finally:
            self.actor.train(was_training)

    def update(self) -> dict[str, float]:
        cfg = self.config
        batch = self.buffer.sample(cfg.batch_size, self.rng, self.device)
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_action, next_logp = self.actor(batch["next_obs"])
            assert next_logp is not None
            q1_t, q2_t = self.target(batch["next_obs"], next_action)
            target = batch["reward"] + cfg.gamma * (1.0 - batch["done"]) * (
                torch.minimum(q1_t, q2_t) - alpha * next_logp
            )
            if cfg.q_target_max is not None:
                target = target.clamp(max=float(cfg.q_target_max))

        q1, q2 = self.critics(batch["obs"], batch["action"])
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        if cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.critics.parameters(), cfg.grad_clip_norm
            )
        self.critic_opt.step()

        action, logp = self.actor(batch["obs"])
        assert logp is not None
        q_pi = torch.minimum(*self.critics(batch["obs"], action))
        actor_loss = (alpha * logp - q_pi).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        if cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_clip_norm)
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for param, target_param in zip(
                self.critics.parameters(), self.target.parameters(), strict=True
            ):
                target_param.lerp_(param, cfg.tau)

        self.steps += 1
        with torch.no_grad():
            saturation = float((action.abs() > 0.95).float().mean().item())
            entropy = float((-logp).mean().item())
            return {
                "step": self.steps,
                "critic_loss": float(critic_loss.detach().item()),
                "actor_loss": float(actor_loss.detach().item()),
                "alpha": float(self.log_alpha.exp().detach().item()),
                "entropy": entropy,
                "q_mean": float(q_pi.mean().detach().item()),
                "q_max": float(torch.maximum(q1, q2).max().detach().item()),
                "target_max": float(target.max().detach().item()),
                "action_saturation": saturation,
            }
