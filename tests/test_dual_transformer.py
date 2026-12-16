"""CPU checks for the dual Transformer. Run with python -m unittest discover -s tests."""

import unittest

import torch

from partymimic import dual
from partymimic.networks import Policy


def make_policy(**kwargs):
    return Policy(126, 515, 29, obs_err=27, velocity=True, ref_enc="dual_transformer",
                  dec_hidden=(64,), kp_skip=([0.25] * 29, (32,)), kp_aux=290, **kwargs)


class DualTransformerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.pi = make_policy()
        self.obs = torch.randn(6, 10, 126)
        self.vel = torch.randn(6, 3)
        self.vel[3] = 0  # standing is still a velocity command
        self.mode = torch.tensor([0, 0, 0, 1, 1, 1])
        self.goal = torch.cat((torch.randn(6, 510), dual.command(self.vel, self.mode)), -1)
        self.pi.update_norms(self.obs[:, -1], self.goal, 3)
        # A nonzero frozen skip makes an accidental skip on the velocity path observable.
        self.pi.kp2q.b1.fill_(0.25)

    def test_layout_and_masking(self):
        x, z, pred = self.pi._dual_features(self.obs, self.goal)
        self.assertEqual(self.pi.dec[0].in_features, 440)
        self.assertEqual(self.pi.enc.motion.query[0].in_features, 215)
        self.assertEqual(self.pi.enc.velocity.query[0].in_features, 135)
        self.assertEqual(self.pi.enc.history[0].attn.h, 4)
        self.assertEqual(tuple(x.shape), (6, 440))
        self.assertEqual(tuple(z.shape), (6, 128))
        self.assertEqual(tuple(pred.shape), (6, 2))
        torch.testing.assert_close(x[:, :93], self.pi.obs_norm(self.obs[:, -1, :93]))
        torch.testing.assert_close(x[:, 221:223], pred)
        torch.testing.assert_close(x[:, 223:351], z)
        torch.testing.assert_close(x[:, -2:], self.goal[:, -2:])
        ref = self.pi.ref_norm(self.obs[:3, :, 93:])
        torch.testing.assert_close(x[:3, 351:-2], torch.cat((ref[..., :6].flatten(1), ref[:, -1, 6:]), -1))
        self.assertEqual(x[3:, 351:-2].count_nonzero().item(), 0)

        a = self.pi(self.obs, self.goal)
        alt_o, alt_g = self.obs.clone(), self.goal.clone()
        alt_o[3:, :, 93:] = 100
        alt_o[:3, :-1, -27:] = 100
        alt_g[3:, :-5] = 100
        alt_g[:3, -5:-2] = 100
        torch.testing.assert_close(self.pi(alt_o, alt_g), a, rtol=0, atol=0)
        torch.testing.assert_close(self.pi.velocity_action(self.obs[3:, :, :93], self.vel[3:]), a[3:])
        torch.testing.assert_close(a[:3], self.pi.dec(x[:3]) + 1)

    def test_history_is_causal_and_estimator_is_command_blind(self):
        tokens = []
        hook = self.pi.enc.history.register_forward_hook(lambda m, inputs, out: tokens.append(out.detach()))
        self.addCleanup(hook.remove)
        _, _, pred = self.pi.forward_dual(self.obs, self.goal)
        other = self.obs.clone()
        other[..., 93:] = 0
        _, _, changed = self.pi.forward_dual(other, self.goal.flip(0))
        torch.testing.assert_close(pred, changed, rtol=0, atol=0)
        other[:, -1, :93] += 1
        self.pi(other, self.goal)
        torch.testing.assert_close(tokens[0][:, :-1], tokens[-1][:, :-1])
        self.assertFalse(torch.equal(tokens[0][:, -1], tokens[-1][:, -1]))

    def test_actor_and_estimator_gradients(self):
        enc = self.pi.enc
        for sl, active, inactive in ((slice(3), enc.motion, enc.velocity), (slice(3, 6), enc.velocity, enc.motion)):
            self.pi.zero_grad(set_to_none=True)
            self.pi(self.obs[sl], self.goal[sl]).sum().backward()
            self.assertGreater(active.attn.q.weight.grad.norm().item(), 0)
            self.assertEqual(inactive.attn.q.weight.grad.count_nonzero().item(), 0)
            self.assertGreater(enc.proj.weight.grad.norm().item(), 0)
            self.assertIsNone(enc.estimator[0].weight.grad)

        self.pi.zero_grad(set_to_none=True)
        _, _, pred = self.pi.forward_dual(self.obs, self.goal)
        pred.square().mean().backward()
        self.assertGreater(enc.estimator[0].weight.grad.norm().item(), 0)
        self.assertGreater(enc.proj.weight.grad.norm().item(), 0)
        self.assertIsNone(self.pi.dec[0].weight.grad)

    def test_velocity_target_is_in_heading_frame(self):
        R = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
        v = torch.tensor([[2., 3., 4.]])
        torch.testing.assert_close(dual.heading_xy((None, R, v)), torch.tensor([[3., -2.]]))

    def test_checkpoint_roundtrip_and_custom_history(self):
        pi = make_policy(hist=6, xattn_dim=64)
        other = make_policy(hist=6, xattn_dim=64)
        other.load_state_dict(pi.state_dict())
        self.assertEqual(pi.dec[0].in_features, 93 + 64 + 2 + 64 + 6 * 6 + 27 + 2)
        torch.testing.assert_close(pi(self.obs[:, -6:], self.goal), other(self.obs[:, -6:], self.goal))
