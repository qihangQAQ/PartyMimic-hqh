"""CPU checks for the single and split sparse5_velocity motion libraries."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from partymimic import dual
from partymimic.motion import MotionLib, motion_path


def clip(path, mode):
    n = 40
    fields = dict(fps=np.array([50]), control_mode=np.int8(mode), joint_pos=np.zeros((n, 29)),
                  body_pos_w=np.zeros((n, 1, 3)), body_quat_w=np.tile([1., 0., 0., 0.], (n, 1, 1)))
    if mode:
        fields["velocity_command"] = np.tile([.5, 0., -.1], (n, 1))
    np.savez(path, **fields)


class MotionDirectoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.general, self.velocity = [Path(temp.name) / mode for mode in dual.MODES]
        self.general.mkdir()
        self.velocity.mkdir()
        self.config = dict(general_motion_dir=str(self.general), velocity_motion_dir=str(self.velocity))

    def load(self, config):
        with patch.dict(os.environ, PM_LAZY_FK="1"):
            return MotionLib.from_dir(motion_path(config, "unused"), None, None, "cpu", labelled=True)

    def test_split_library(self):
        clip(self.general / "z.npz", 0)
        clip(self.general / "a.npz", 0)
        clip(self.velocity / "a.npz", 1)
        (self.velocity / "test").mkdir()
        clip(self.velocity / "test" / "ignored.npz", 1)
        motion = self.load(self.config)
        self.assertEqual(motion.names, ["general/a", "z", "velocity/a"])
        self.assertEqual(motion.control_mode.tolist(), [0, 0, 1])
        self.assertEqual(motion.velocity_command[:80].count_nonzero().item(), 0)
        torch.testing.assert_close(motion.velocity_command[80], torch.tensor([.5, 0., -.1]))
        pools = dual.TrainingPools(motion, 10, .3, 32)
        self.assertEqual(pools.counts, (7, 3))
        for mode, _, bins in pools.groups:
            self.assertTrue((motion.control_mode[motion.bin_clip[bins]] == mode).all())

        for i, directory in enumerate((self.general, self.velocity)):
            boxes = {"a": [[i + 1, 0, 0, 1, 1, 1, 0]]}
            (directory / "terrain.json").write_text(json.dumps(boxes))
        self.assertEqual(motion.set_terrain(motion_path(self.config, "unused")), 2)
        self.assertEqual(motion.terrain_boxes[[0, 2], 0, 0].tolist(), [1, 2])

    def test_mixed_library(self):
        clip(self.general / "a.npz", 1)
        clip(self.general / "b.npz", 0)
        motion = self.load(dict(motion_dir=str(self.general)))
        self.assertEqual(motion.control_mode.tolist(), [1, 0])
        self.assertEqual(motion_path({}, "fallback"), "fallback")

    def test_empty_or_mislabelled(self):
        clip(self.general / "a.npz", 0)
        with self.assertRaisesRegex(ValueError, "velocity.*labelled NPZ"):
            self.load(self.config)
        clip(self.velocity / "b.npz", 0)
        with self.assertRaisesRegex(ValueError, "b.npz.*control_mode=1"):
            self.load(self.config)
        clip(self.general / "a.npz", 1)
        with self.assertRaisesRegex(ValueError, "a.npz.*control_mode=0"):
            self.load(self.config)

    def test_invalid_cli_combinations(self):
        dual_args = ["--interface", dual.INTERFACE]
        pair = ["--general_motion_dir", str(self.general), "--velocity_motion_dir", str(self.velocity)]
        for flags, message in ((pair, "require --interface sparse5_velocity"),
                               (dual_args + pair[:2], "provide both"),
                               (dual_args + pair[2:], "provide both"),
                               (dual_args + pair + ["--motion_dir", "."], "use either")):
            with self.subTest(flags=flags):
                result = subprocess.run([sys.executable, "-m", "partymimic.train", *flags],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)
