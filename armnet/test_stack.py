import unittest

import mujoco as mj
import numpy as np
import stack


class StackTest(unittest.TestCase):
    def test_policy_only_replay_and_paired_layouts(self):
        import run as eval_bc

        cases = eval_bc.cases()
        self.assertEqual(len(cases), 70)
        for fresh, shifted in zip(cases[50:60], cases[60:], strict=True):
            self.assertEqual(fresh["seed"], shifted["seed"])
            self.assertEqual(fresh["noise"], shifted["noise"])
            self.assertEqual(shifted["dy"], -0.045)
        model = stack.scene(101, dy=-0.045)
        reference = stack.scene(101)
        np.testing.assert_allclose(
            model.key_qpos[0, [17, 24]], reference.key_qpos[0, [17, 24]] - 0.045
        )
        actions = []
        expert = stack.rollout(model, lambda d, a: actions.append(a), decimation=25)
        self.assertTrue(expert["success"])
        replay = stack.rollout(
            model, decimation=25, controller=lambda data: iter(actions)
        )
        self.assertEqual(expert, replay)
        early = stack.rollout(
            model,
            decimation=25,
            controller=lambda data: iter(actions),
            success_interval=8,
        )
        self.assertTrue(early["success"])
        self.assertEqual(round(early["duration_s"] * 20) % 8, 0)
        self.assertLess(early["duration_s"], replay["duration_s"])
        idle = stack.rollout(
            model, decimation=25, controller=lambda data: [model.key_ctrl[0]] * 240
        )
        self.assertFalse(idle["success"])
        self.assertEqual(idle["stages"], {})
        self.assertAlmostEqual(idle["duration_s"], 12)

    def test_export_units(self):
        from dataset import policy_rows

        qpos = np.arange(60, dtype=float).reshape(2, 30)
        qpos[:, [6, 14]] = [[-0.001, 0.0475], [0.02375, 0.049]]
        ctrl = np.arange(28, dtype=float).reshape(2, 14)
        ctrl[:, [6, 13]] = [[0.0475, 0], [0, 0.02375]]
        state, action = policy_rows(qpos, ctrl)
        np.testing.assert_array_equal(state[:, :6], qpos[:, :6])
        np.testing.assert_array_equal(state[:, 7:13], qpos[:, 8:14])
        np.testing.assert_array_equal(state[:, [6, 13]], [[0, 1], [0.5, 1]])
        np.testing.assert_array_equal(action[:, [6, 13]], [[1, 0], [0, 0.5]])
        np.testing.assert_array_equal(action[:, 7:13], ctrl[:, 7:13])
        with self.assertRaises(ValueError):
            policy_rows(qpos, ctrl[:-1])

    def test_hold_requires_continuous_clear_settled_contact(self):
        for failure in (
            {"clear": False},
            {"settled": False},
            {"supported": False},
            {"offset": [0, 0, -0.05]},
            {"offset": [0.03, 0, 0.05]},
        ):
            with self.subTest(failure=failure):
                good = {
                    "clear": True,
                    "settled": True,
                    "supported": True,
                    "offset": [0, 0, 0.05],
                }
                hold = stack.Hold(0.002)
                for _ in range(499):
                    self.assertFalse(hold.update(**good))
                self.assertFalse(hold.update(**(good | failure)))
                for _ in range(499):
                    self.assertFalse(hold.update(**good))
                self.assertTrue(hold.update(**good))
                self.assertFalse(hold.update(**(good | failure)))

    def test_far_corner_stays_inside_wrist_limit(self):
        model = stack.scene(3)
        red = model.key_qpos[0, 16:19]
        for green in (model.key_qpos[0, 23:26], np.array([0.62, -0.19, 0.775])):
            path = np.array(list(stack.commands(model, red, green, decimation=25)))
            self.assertGreater(
                path[:, 10].min(), model.joint("right_joint4").range[0] + 0.04
            )

    def test_record_before_command_at_20hz(self):
        model = stack.scene(1)
        rows = []

        def capture(data, action):
            rows.append((data.time, data.qpos.copy(), action.copy()))

        result = stack.rollout(model, capture, decimation=25)
        self.assertTrue(result["success"])
        self.assertEqual(len(rows), 203)
        np.testing.assert_allclose(
            [r[0] for r in rows], np.arange(203) / 20, atol=1e-10
        )
        replay = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, replay, 0)
        for _, state, action in rows:
            np.testing.assert_allclose(state, replay.qpos, atol=1e-8)
            replay.ctrl[:] = action
            for _ in range(25):
                mj.mj_step(model, replay)
                mj.mj_forward(model, replay)

    def test_seed_zero(self):
        model = stack.scene(0)
        self.assertEqual(model.nu, 14)
        self.assertEqual(model.neq, 2)  # only the ABC finger couplings
        result = stack.rollout(model)
        self.assertEqual(
            list(result["stages"]), ["grasp", "lift", "transport", "stack"]
        )
        self.assertTrue(result["success"])
        self.assertGreater(result["left_camera_travel_m"], 0.1)
        self.assertLess(result["offset_mm"], 10)
        self.assertFalse(np.allclose(model.key_qpos, stack.scene(1).key_qpos))

    def test_left_wrist_sees_both_cubes_before_pick(self):
        model = stack.scene(0)
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, 0)
        mj.mj_forward(model, data)
        cubes = ("red", "green")
        targets = [data.body(c).xpos.copy() for c in cubes]
        for tick, action in enumerate(stack.commands(model, *targets)):
            data.ctrl[:] = action
            mj.mj_step(model, data, nstep=stack.DECIMATION)
            if tick == 60:
                break
        mj.mj_forward(model, data)
        with mj.Renderer(model, height=168, width=224) as renderer:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="left")
            ids, types = renderer.render().transpose(2, 0, 1)
            for name in cubes:
                visible = (types == mj.mjtObj.mjOBJ_GEOM) & (ids == model.geom(name).id)
                self.assertGreater(np.count_nonzero(visible), 300, name)


if __name__ == "__main__":
    unittest.main()
