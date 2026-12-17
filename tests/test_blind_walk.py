"""CPU checks for the deployed G1 BlindWalk controller. No window or dataset required."""

import unittest
from unittest.mock import patch

import glfw
import mujoco
import numpy as np
import torch

from partymimic.g1_blind_walk.config import POLICY_DIR, load_config
from partymimic.g1_blind_walk.policy import BlindWalkPolicy, load_actor
from tools.play_blind_walk import BlindWalkPlayback, KEY_COMMANDS
from tools.play_dual import Keyboard


@unittest.skipUnless(POLICY_DIR.is_dir(), "optional legacy Unitree export")
class BlindWalkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.sim = BlindWalkPlayback()

    def setUp(self):
        self.sim.reset()

    def test_robot_and_target_slew(self):
        model, data = self.sim.model, self.sim.data
        self.assertEqual(model.opt.timestep, 0.001)
        self.assertAlmostEqual(data.qpos[2], 0.8)
        np.testing.assert_allclose(data.qpos[7:][self.cfg.policy_to_sdk], self.cfg.default_pos)
        np.testing.assert_allclose(model.dof_armature[6:], 0.01)
        for actuator, sdk in enumerate(self.sim.actuator_joints):
            joint = model.joint(sdk + 1).name
            if joint.endswith("ankle_pitch_joint"):
                self.assertEqual(model.actuator_gainprm[actuator, 0], 20)
                self.assertEqual(model.actuator_biasprm[actuator, 2], -2)
                self.assertEqual(model.actuator_forcerange[actuator, 1], 35)
        sent = [data.ctrl.copy()]
        step = mujoco.mj_step

        def record(model, data):
            sent.append(data.ctrl.copy())
            step(model, data)

        with patch.object(mujoco, "mj_step", record):
            self.sim.step(torch.zeros(1, 3))
        self.assertEqual(len(sent), 21)
        self.assertAlmostEqual(data.time, 0.02)
        self.assertAlmostEqual(np.abs(np.diff(sent, axis=0)).max(), 0.02)

    def test_history_and_joint_order(self):
        policy = BlindWalkPolicy(self.cfg, backend="torchscript")
        qpos = torch.tensor(self.sim.data.qpos, dtype=torch.float32)[None]
        qvel = torch.zeros(1, 35)
        policy.reset(qpos, qvel)
        qvel[0, 3:6] = torch.tensor([0.1, -0.2, 0.3])
        qvel[0, 6:] = torch.arange(29)
        qpos[0, 7 + 6] += 0.3  # right hip pitch is policy joint 1
        action = torch.arange(29, dtype=torch.float32)[None] / 10
        with patch.object(policy, "actor", return_value=action):
            target = policy.step(qpos, qvel, torch.tensor([[-1., 0.7, 3.]]))
        obs = policy.observe(qpos, qvel, torch.zeros(1, 3))[0]
        self.assertEqual(obs.shape, (480,))
        torch.testing.assert_close(obs[:9], torch.zeros(9))
        torch.testing.assert_close(obs[9:15], qvel[0, 3:6].repeat(2))
        torch.testing.assert_close(obs[15:30], torch.tensor([0., 0., -1.]).repeat(5))
        torch.testing.assert_close(obs[30:45], torch.tensor([0.] * 9 + [-0.6, 0.5, 2.] + [0.] * 3))
        self.assertAlmostEqual(obs[45:190].view(5, 29)[-1, 1].item(), 0.3)
        self.assertAlmostEqual(obs[190:335].view(5, 29)[-1, 1].item(), 0.3)
        torch.testing.assert_close(obs[335:], torch.cat((torch.zeros(116), action[0])))
        torch.testing.assert_close(target[:, self.cfg.policy_to_sdk], policy.default + 0.25 * action)
        policy.reset(qpos, qvel)
        self.assertEqual(policy.last_action.count_nonzero().item(), 0)
        torch.testing.assert_close(policy.history[:, 0], policy.history[:, -1])

    @torch.inference_mode()
    def test_actor_equivalence(self):
        obs = torch.randn(8, 480, generator=torch.Generator().manual_seed(123))
        expected = torch.cat([self.sim.policy.actor(row) for row in obs.split(1)])
        actual = load_actor("torchscript")(obs)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-5)

    def test_keyboard(self):
        keys = Keyboard(KEY_COMMANDS)
        for key in (glfw.KEY_W, glfw.KEY_A, glfw.KEY_Q):
            keys.on_key(None, key, 0, glfw.PRESS, 0)
        torch.testing.assert_close(keys.command(), torch.tensor([[0.5, 0.5, 1.]]))
        keys.on_key(None, glfw.KEY_W, 0, glfw.RELEASE, 0)
        torch.testing.assert_close(keys.command(), torch.tensor([[0., 0.5, 1.]]))
        keys.on_focus(None, False)
        torch.testing.assert_close(keys.command(), torch.zeros(1, 3))
        keys.on_key(None, glfw.KEY_S, 0, glfw.PRESS, 0)
        torch.testing.assert_close(keys.command(), torch.tensor([[-0.6, 0., 0.]]))
        keys.on_key(None, glfw.KEY_R, 0, glfw.PRESS, 0)
        self.assertTrue(keys.reset)
        torch.testing.assert_close(keys.command(), torch.zeros(1, 3))

    @torch.inference_mode()
    def test_walk_turn_and_stop(self):
        for key in (None, glfw.KEY_W, glfw.KEY_S, glfw.KEY_A, glfw.KEY_D, glfw.KEY_Q, glfw.KEY_E, None):
            command = torch.tensor([KEY_COMMANDS.get(key, (0., 0., 0.))])
            velocity = []
            for _ in range(100):
                self.sim.step(command)
                self.assertGreater(self.sim.data.qpos[2], 0.6)
                velocity.append(self.sim.measured_velocity())
            np.testing.assert_allclose(np.mean(velocity[-50:], axis=0), command[0].numpy(), atol=0.25)
