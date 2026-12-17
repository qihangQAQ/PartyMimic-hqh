"""CPU tests for the BlindWalk motion collector. No CUDA, window or external data required."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from partymimic.g1_blind_walk.commands import CommandStream, FPS, WEIGHTS, XSomaBasicStream
from partymimic.g1_blind_walk.config import POLICY_DIR, load_config
from partymimic.g1_blind_walk.policy import BlindWalkPolicy
from partymimic.g1_blind_walk.recording import Recorder, WARMUP, local_pose, rejection_reason, save_clip
from partymimic.g1_blind_walk.sim import measured_velocity
from partymimic.rotations import quat_to_mat
from tools.data.analyze_velocity_motion import axis_windows, load_trace
from tools.data.generate_velocity_motion import allocation
from tools.play_velocity_motion import load_clip


class VelocityCollectionTest(unittest.TestCase):
    # The recorded data format and command stream remain testable without the optional teacher.
    limits = np.array([[-.6, 1.], [-.5, .5], [-2., 2.]])

    def test_default_split(self):
        args = SimpleNamespace(hours=50., test_hours=1.2, clip_duration=20., num_envs=1024)
        self.assertEqual(allocation(args), ([9000, 216], [1000, 24]))
        args.test_hours = 0.
        self.assertEqual(allocation(args), ([9000, 0], [1024, 0]))

    def test_xsoma_basic_commands(self):
        stream = XSomaBasicStream(42, 0, 9)
        commands, plan = stream.take(300000)
        limits = np.array(stream.limits, np.float32)
        np.testing.assert_array_equal(commands, commands.clip(*limits.T))
        self.assertEqual(set(stream.weights), {s.kind for s in plan})
        slow = np.array([s.target for s in plan if s.kind == "slow"])
        self.assertTrue((np.count_nonzero(slow, axis=1) == 1).all())
        self.assertTrue((slow.min(0) < 0).all() and (slow.max(0) > 0).all())
        self.assertTrue((np.abs(slow[slow != 0]) >= .05).all())
        self.assertLessEqual(np.abs(slow).max(), .3)
        self.assertTrue(any(a.kind != "stand" and b.kind != "stand" for a, b in zip(plan, plan[1:])))
        world = Recorder(42, 0, 9, XSomaBasicStream)
        np.testing.assert_array_equal(np.concatenate([world.commands(1000) for _ in range(3)]), commands[:3000])
        world.restart()
        expected, _ = XSomaBasicStream(42, 0, 9, 1).take(1000)
        np.testing.assert_array_equal(world.commands(1000)[WARMUP:], expected[:-WARMUP])

    def test_xsoma_phase_and_signed_response(self):
        trace = np.zeros((FPS, 73), np.float32)
        trace[:, 2:4] = [.8, 1.]
        trace[:, 37] = -.125
        trace[:, 40] = -.1
        trace[:, 42:71] = np.arange(29)
        phase = np.arange(FPS)[:, None] * (2 * np.pi / FPS) + [0., -np.pi]
        trace[:, 71:] = (phase + np.pi) % (2 * np.pi) - np.pi
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.npz"
            save_clip(path, trace)
            limits = np.asarray(XSomaBasicStream.limits)
            saved = load_trace(path, FPS, limits, phase_start=100)
            np.testing.assert_array_equal(saved, trace[:, :71])
            with self.assertRaisesRegex(ValueError, "phase disagrees"):
                load_trace(path, FPS, limits, phase_start=101)
        bins = {("right", 2): []}
        axis_windows(SimpleNamespace(target=(0., -.125, 0.)), trace[:, 36:42], bins)
        np.testing.assert_allclose(bins["right", 2], [[.125, .1]])

    def test_command_continuity_seed_and_coverage(self):
        size = 20 * FPS
        stream = CommandStream(42, 0, 2)
        clips = [stream.take(size) for _ in range(30)]
        actual = np.concatenate([c for c, _ in clips])
        full, plan = CommandStream(42, 0, 2).take(len(actual))
        np.testing.assert_array_equal(full, actual)
        self.assertFalse(np.array_equal(full, CommandStream(42, 1, 2).take(len(actual))[0]))
        self.assertTrue(any(p[0].start < 0 for _, p in clips))
        self.assertTrue(np.all(np.abs(actual - actual.clip(*self.limits.T)) < 1e-6))
        self.assertEqual({s.kind for s in plan}, set(WEIGHTS))
        self.assertTrue(all(25 <= s.frames <= 750 for s in plan))
        for cmd, segments in clips:
            intervals = [s.interval(size) for s in segments]
            self.assertEqual(sum(b-a for a, b in intervals), size)
            for s, (a, b) in zip(segments, intervals):
                held = cmd[max(0, s.start+s.ramp):b]
                self.assertTrue((np.abs(held - s.target) < 1e-6).all())

    def test_recovery_excludes_warmup_and_preserves_commands(self):
        for frames in (WARMUP, 1000):
            world = Recorder(123, 0, 4)
            world.commands(frames)
            world.restart()
            first = world.commands(frames)
            self.assertFalse(first[:WARMUP].any())
            self.assertIsNone(world.consume(first))
            a, plan = world.consume(world.commands(frames))
            b, _ = world.consume(world.commands(frames))
            expected, segments = CommandStream(123, 0, 4, 1).take(2 * frames)
            np.testing.assert_array_equal(np.concatenate((a, b)), expected)
            self.assertEqual(plan[0], segments[0])

    @unittest.skipUnless(POLICY_DIR.is_dir(), "optional legacy Unitree export")
    def test_partial_policy_reset(self):
        config = load_config()
        np.testing.assert_allclose(config.command_limits, self.limits)
        policy = BlindWalkPolicy(config, backend="torchscript")
        qpos, qvel = torch.zeros(2, 36), torch.zeros(2, 35)
        qpos[:, 3] = 1
        policy.reset(qpos, qvel)
        policy.step(qpos, qvel, torch.ones(2, 3))
        hist, action = policy.history[0].clone(), policy.last_action[0].clone()
        qpos[1, 7] += .25
        policy.reset(qpos, qvel, torch.tensor([1]))
        torch.testing.assert_close(hist, policy.history[0])
        torch.testing.assert_close(action, policy.last_action[0])
        self.assertEqual(int(policy.last_action[1].count_nonzero()), 0)
        torch.testing.assert_close(policy.history[1, 0], policy.history[1, -1])

    def test_heading_and_normalization(self):
        trace = np.zeros((2, 71), np.float32)
        trace[:, :3] = [[2, 3, .78], [2, 4, .76]]
        # Initial yaw pi/2 and nonzero roll. Frame 2 uses the opposite quaternion sign.
        c, s = np.cos(.15), np.sin(.15)
        trace[:, 3:7] = np.array([c, s, s, c]) / np.sqrt(2)
        trace[1, 3:7] *= -1
        pos, quat = local_pose(trace)
        np.testing.assert_allclose(pos, [[0, 0, .78], [1, 0, .76]], atol=1e-6)
        np.testing.assert_allclose(quat, [[c, s, 0, 0]] * 2, atol=1e-6)
        qpos = torch.from_numpy(trace[:, :36])
        vel = torch.zeros(2, 35)
        vel[:, 1] = .6
        vel[:, 3:6] = quat_to_mat(qpos[:, 3:7])[:, 2, :] * -.8
        torch.testing.assert_close(measured_velocity(qpos, vel), torch.tensor([[.6, 0., -.8]] * 2))

    def test_round_trip_and_failures(self):
        trace = np.zeros((50, 71), np.float32)
        trace[:, 2:4] = [.78, 1.]
        trace[:, 36] = .5
        trace[:, 39] = .4
        trace[:, 42:] = np.arange(29)
        self.assertIsNone(rejection_reason(trace))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.npz"
            save_clip(path, trace)
            np.testing.assert_array_equal(load_trace(path, len(trace), self.limits), trace)
            pose, command, fps, actual = load_clip(path, SimpleNamespace(num_joints=29))
            self.assertEqual(fps, FPS)
            np.testing.assert_array_equal(pose, trace[:, :36])
            np.testing.assert_array_equal(command, trace[:, 36:39])
            np.testing.assert_array_equal(actual, trace[:, 39:42])
        for col, value, reason in ((2, .2, "low_pelvis"), (3, 0, "invalid_quaternion"),
                                   (7, 1., "joint_jump"), (50, np.nan, "nonfinite")):
            bad = trace.copy()
            bad[-1, col] = value
            self.assertEqual(rejection_reason(bad), reason)
        trace[-1, 3:7] = [0., 1., 0., 0.]
        self.assertEqual(rejection_reason(trace), "pelvis_tilt")
