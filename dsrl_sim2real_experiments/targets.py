"""BiYAM H16 targets in LeRobot units. The anchor is always the raw latest observation."""

from dataclasses import dataclass

import numpy as np

OFFSETS = np.arange(-1, 15)
EXECUTE = slice(1, 9)
GRIPPERS = [6, 13]


def action_windows(actions):
    """Edge-pad one episode exactly as for two observations and horizon 16."""
    indices = np.arange(len(actions))[:, None] + OFFSETS
    return actions[indices.clip(0, len(actions) - 1)]


@dataclass(frozen=True)
class ActuatorTargets:
    state_bounds: np.ndarray  # (2, 14): low, high
    action_bounds: np.ndarray  # (2, 16, 14)

    @classmethod
    def fit(cls, episodes):
        """Fit on (measured states, absolute commands) pairs from training only."""
        episodes = list(episodes)
        for states, actions in episodes:
            if (
                states.shape != actions.shape
                or states.shape != (len(states), 14)
                or not np.isfinite(states).all()
                or not np.isfinite(actions).all()
            ):
                raise ValueError("expected finite, aligned 14-D episode rows")
        states = np.concatenate([s for s, _ in episodes])
        grippers = np.concatenate([a[:, GRIPPERS] for _, a in episodes])
        percentiles = [0.0, 1.0]
        bounds = np.empty((2, len(OFFSETS), 14))
        for slot, lag in enumerate(OFFSETS):
            # Exclude padded samples, including the previous action at t=0.
            pairs = []
            for state, action in episodes:
                t = np.arange(max(0, -lag), len(action) - max(0, lag))
                pairs.append(action[t + lag] - state[t].astype(float))
            bounds[:, slot] = np.quantile(np.concatenate(pairs), percentiles, axis=0)
        bounds[:, :, GRIPPERS] = np.quantile(grippers, percentiles, axis=0)[:, None, :]
        return cls(np.quantile(states, percentiles, axis=0), bounds)
