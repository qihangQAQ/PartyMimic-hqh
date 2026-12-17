"""CPU checks for the port of the XSoma blind_walk_v2 0029 averaged actor."""

import unittest

import glfw
import numpy as np
import torch

from partymimic.g1_blind_walk_xsoma.config import CONTROL_DT, DEFAULT_Q, EFFORT
from tools.play_blind_walk_xsoma import BlindWalkPlayback, KEY_COMMANDS
from tools.play_dual import Keyboard


class XSomaPlaybackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = BlindWalkPlayback()

    def setUp(self):
        self.sim.reset()

    def test_jax_reference_and_reset(self):
        # First raw action from XSoma's native JAX player after reset, with a zero command.
        expected = np.array([
            -.0311493, .1086649, -.2460619, -.3396762, .3321936, -.1019958,
            -.0258442, -.1545520, .1688332, -.2633097, .3475586, .0506585,
            .0286133, .0690232, -.0258470, -.0037344, .2253204, .0880052,
            -.1961620, -.0167681, -.0575516, .0029068, -.0847469, -.2321919,
            -.0266760, -.1864875, -.0117514, -.0421134, .0067020,
        ])
        sim = self.sim
        sim.step(torch.zeros(1, 3))
        np.testing.assert_allclose(sim.last_action[0].numpy(), expected, atol=2e-6)
        self.assertAlmostEqual(sim.data.time, CONTROL_DT)
        np.testing.assert_allclose(sim.data.ctrl[:6], [-.698285, 3.132841, -1.561918, -.728185, -.150463, -.023417],
                                   atol=2e-5)
        sim.reset()
        self.assertEqual(sim.frame, 0)
        self.assertEqual(sim.data.time, 0)
        self.assertFalse(sim.last_action.any())
        np.testing.assert_array_equal(sim.data.qpos[7:], DEFAULT_Q)
        np.testing.assert_allclose(sim.measured_velocity(), 0.)

    def test_command_phase_and_observation_order(self):
        q = torch.from_numpy(self.sim.data.qpos).float().repeat(2, 1)
        v = torch.zeros(2, 35)
        v[:, 3:6] = torch.tensor([.4, -.8, 1.2])
        v[:, 6:] = 4.
        last = torch.arange(29).float().repeat(2, 1)
        cmd = torch.tensor([[0., 0., 0.], [.8, -.3, .5]])
        obs = self.sim.policy.observation(q, v, last, cmd, torch.tensor([9, 0]))
        self.assertEqual(obs.shape, (2, 100))
        torch.testing.assert_close(obs[:, :29], last)
        torch.testing.assert_close(obs[1, 29:35], torch.tensor([.1, -.2, .3, .5, .8, -.3]))
        torch.testing.assert_close(obs[:, 35:37], torch.tensor([[-1., -1.], [1., -1.]]))
        torch.testing.assert_close(obs[:, 37:66], torch.zeros(2, 29))
        torch.testing.assert_close(obs[:, 66:95], torch.full((2, 29), .2))
        torch.testing.assert_close(obs[:, 95:98], torch.tensor([[0., 0., -1.]]).repeat(2, 1))
        obs = self.sim.policy.observation(q, v, last, cmd, 10)
        torch.testing.assert_close(obs[:, 98:], torch.tensor([[0., 0.], [.9510565, -.9510565]]))

    def test_playback_and_foot_contacts(self):
        sim = self.sim
        self.assertEqual(sim.model.opt.timestep, .005)
        left = sim.model.geom("robot/left_foot1_collision")
        right = sim.model.geom("robot/right_foot1_collision")
        self.assertTrue(left.contype[0] & right.conaffinity[0])
        self.assertTrue(right.contype[0] & left.conaffinity[0])
        keys = Keyboard(KEY_COMMANDS)
        keys.on_key(None, glfw.KEY_A, 0, glfw.PRESS, 0)
        torch.testing.assert_close(keys.command(), torch.tensor([[0., .5, 0.]]))
        for _ in range(50):
            sim.step(keys.command())
            self.assertTrue(np.isfinite(sim.measured_velocity()).all())
            self.assertTrue((np.abs(sim.data.ctrl) <= EFFORT).all())
            self.assertGreater(sim.data.qpos[2], .6)
        self.assertAlmostEqual(sim.data.time, 1.)
