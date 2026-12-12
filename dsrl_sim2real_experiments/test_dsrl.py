"""Run from dsrl_sim2real_experiments/ with the released weights."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(
    os.getenv("STACK_DSRL_TEST"), "requires the released model and CUDA"
)
class ManchesterTest(unittest.TestCase):
    def test_mapper_rewards_and_eval_isolation(self):
        from dsrl import Learner

        agent = Learner(20)
        obs = np.zeros(20, dtype=np.float32)
        # The untrained actor's deterministic mean is exactly zero.
        np.testing.assert_array_equal(agent.choose(obs, train=False), 0)
        noise = agent.map_noise(agent.sac.act(obs))
        self.assertEqual(noise.shape, (16, 14))
        self.assertAlmostEqual(float(np.linalg.norm(noise)), np.sqrt(224), places=5)
        np.testing.assert_array_equal(
            np.unique(noise, return_counts=True)[1], [16] * 14
        )
        agent.finish(obs, success=True, train=False)
        self.assertEqual(agent.sac.buffer.size, 0)
        for ep in (1, 2):
            for tick in range(5):
                agent.choose(obs + tick, train=True)
            agent.finish(obs + 5, success=ep == 2, train=True)
        buffer = agent.sac.buffer
        self.assertEqual(agent.sac.steps, 20)
        np.testing.assert_array_equal(buffer.reward[:10], [-1] * 9 + [0])
        np.testing.assert_array_equal(buffer.done[:10], [0] * 9 + [1])
        np.testing.assert_array_equal(buffer.next_obs[:5, 0], np.arange(1, 6))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.safetensors"
            agent.export(path)
            loaded = Learner.from_actor(path)
            np.testing.assert_array_equal(
                loaded.choose(obs, False), agent.choose(obs, False)
            )
            with self.assertRaisesRegex(ValueError, "inference-only"):
                loaded.choose(obs, True)

    def test_matches_frozen_policy_with_supplied_noise(self):
        import torch
        from dsrl import Bridge, Learner

        bridge = Bridge(Path(os.environ["STACK_DSRL_TEST"]) / "bc")
        rng = np.random.default_rng(7)
        states = rng.uniform(0, 1, (2, 14)).astype(np.float32)
        images = rng.integers(256, size=(2, 3, 168, 224, 3), dtype=np.uint8)
        obs, cond, anchor = bridge.encode(states, images, 8)
        self.assertAlmostEqual(obs[-1], 0.4 / 30)
        np.testing.assert_allclose(obs[[-9, -2]], states[-1, [6, 13]])
        agent = Learner(len(obs))
        noise = agent.choose(obs, True)
        chunk = bridge.plan(cond, anchor, noise)
        net = bridge.policy
        net.reset()
        with torch.no_grad():
            # Fill the observation history, then force a new decision.
            net.select_action(bridge.frame(states[:1], images[:1]))
            net._queues["action"].clear()
            actions = []
            for _ in range(8):
                out = net.select_action(
                    bridge.frame(states[1:], images[1:]),
                    noise=torch.from_numpy(noise).cuda()[None],
                )
                actions.append(bridge.post(out).cpu().numpy()[0])
        np.testing.assert_allclose(chunk, actions, atol=1e-6, rtol=0)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))


if __name__ == "__main__":
    unittest.main()
