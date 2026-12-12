"""LeRobot 0.5.1 plugin: H16 diffusion with per-offset relative joint targets."""

from dataclasses import dataclass, field

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.utils.constants import ACTION, OBS_STATE
from targets import EXECUTE, GRIPPERS


@PreTrainedConfig.register_subclass("actuator_diffusion")
@dataclass
class ActuatorDiffusionConfig(DiffusionConfig):
    # The standard processors still handle images. The model needs the raw
    # measured pose, not a normalized or clipped observation, as the anchor.
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )
    state_bounds: list[list[float]] = field(default_factory=list)
    action_bounds: list[list[list[float]]] = field(default_factory=list)
    right_only: bool = False


def _scale(x, bounds):
    low, high = bounds
    width = high - low
    z = 2 * (x - low) / width.masked_fill(width == 0, 1.0) - 1
    return z.masked_fill(width == 0, 0.0).clamp(-1, 1)


class ActuatorDiffusionPolicy(DiffusionPolicy):
    config_class = ActuatorDiffusionConfig
    name = "actuator_diffusion"

    def __init__(self, config, **kwargs):
        if (
            config.n_obs_steps,
            config.horizon,
            config.n_action_steps,
            config.noise_scheduler_type,
            config.clip_sample,
            config.clip_sample_range,
            config.action_feature.shape[0],
        ) != (2, 16, 8, "DDIM", True, 1.0, 14):
            raise ValueError(
                "expected H16 DDIM, two observations, eight commands and ±1 clipping"
            )
        if any(
            config.normalization_mapping[k] != NormalizationMode.IDENTITY
            for k in ("STATE", "ACTION")
        ):
            raise ValueError("state and action must reach the policy in raw YAM units")
        if config.right_only:
            raise ValueError("Both arms are required")
        super().__init__(config, **kwargs)
        for name, shape in (("state_bounds", (2, 14)), ("action_bounds", (2, 16, 14))):
            bounds = torch.tensor(getattr(config, name), dtype=torch.float32)
            if (
                bounds.shape != shape
                or not bounds.isfinite().all()
                or (bounds[0] > bounds[1]).any()
            ):
                raise ValueError(
                    f"invalid {name}: expected ordered finite bounds {shape}"
                )
            # Serialized in config.json; buffers follow the policy device.
            self.register_buffer(name, bounds, persistent=False)
        mask = torch.ones(14)
        mask[GRIPPERS] = 0
        self.register_buffer("joint_mask", mask, persistent=False)

    def normalize_state(self, states):
        return _scale(states, self.state_bounds)

    def encode(self, actions, anchor):
        targets = _scale(
            actions - anchor[:, None] * self.joint_mask, self.action_bounds
        )
        return targets

    def decode(self, predictions, anchor):
        low, high = self.action_bounds[:, EXECUTE]
        offsets = low + (predictions.clamp(-1, 1) + 1) * 0.5 * (high - low)
        return offsets + anchor[:, None] * self.joint_mask

    def forward(self, batch):
        states = batch[OBS_STATE]
        return super().forward(
            {
                **batch,
                OBS_STATE: self.normalize_state(states),
                ACTION: self.encode(batch[ACTION], states[:, -1]),
            }
        )

    @torch.no_grad()
    def predict_action_chunk(self, batch, noise=None):
        # LeRobot queues observations before this call, then queues our absolute
        # outputs. Later observations cannot move commands already in the queue.
        history = {
            k: torch.stack(list(self._queues[k]), dim=1)
            for k in batch
            if k in self._queues
        }
        states = history[OBS_STATE]
        history[OBS_STATE] = self.normalize_state(states)
        return self.decode(
            self.diffusion.generate_actions(history, noise=noise), states[:, -1]
        )
