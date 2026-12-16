"""BONES-SEED conversion checks using a small local G1 archive."""

import csv
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from partymimic.dual import read_control
from tools.data import generate_general_motion as general


def csv_clip(frames):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(general.csv_header())
    for i in range(frames):
        writer.writerow([i, i, 0, 80, 0, 0, 90, 180] + [0] * 28)
    return out.getvalue().encode()


class GeneralMotionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.args = SimpleNamespace(src=root / "g1.tar.gz", metadata=root / "metadata.csv",
                                    output=root / "general", workers=1, limit=None, resume=False)

    def archive(self, entries):
        with tarfile.open(self.args.src, "w:gz") as archive:
            for name, payload in entries:
                info = tarfile.TarInfo("g1/csv/240101/" + name + ".csv")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

    def test_walk_mirror_short_and_resume(self):
        self.args.metadata.write_text("move_g1_path,move_duration_frames\n"
                                      "g1/csv/240101/walk_ff_loop_000.csv,121\n"
                                      "g1/csv/240101/walk_ff_loop_000_M.csv,70\n")
        self.archive([("walk_ff_loop_000", csv_clip(121)), ("walk_ff_loop_000_M", csv_clip(70))])
        general.generate(self.args)
        regular = self.args.output / "motions/walk_ff_loop_000.npz"
        short = self.args.output / "short/walk_ff_loop_000_M.npz"
        for path, n in ((regular, 51), (short, 29)):
            self.assertTrue(general.check_existing(path, n))
            with np.load(path) as d:
                self.assertEqual(read_control(d, path, n), (0, None))
                self.assertNotIn("velocity_command", d.files)
                self.assertNotIn("velocity_command_raw", d.files)
                np.testing.assert_allclose(d["joint_pos"][:, 0], np.pi)
                np.testing.assert_allclose(d["body_pos_w"][1, 0], [.024, 0, .8])
                np.testing.assert_allclose(d["body_quat_w"][0, 0], [2**-.5, 0, 0, 2**-.5], atol=1e-6)
        stamp = regular.stat().st_mtime_ns
        with self.assertRaisesRegex(ValueError, "overwrite"):
            general.generate(self.args)
        self.args.resume = True
        general.generate(self.args)
        self.assertEqual(stamp, regular.stat().st_mtime_ns)
        self.args.limit = 1
        with self.assertRaisesRegex(ValueError, "settings changed"):
            general.generate(self.args)

    def test_incomplete_and_malformed_input(self):
        self.args.metadata.write_text("move_g1_path,move_duration_frames\n"
                                      "g1/csv/240101/bad.csv,121\n"
                                      "g1/csv/240101/absent.csv,121\n")
        self.archive([("bad", csv_clip(120)), ("unexpected", b""), ("bad", b"")])
        with self.assertRaisesRegex(SystemExit, "Input issues"):
            general.generate(self.args)
        summary = json.loads((self.args.output / "analysis/summary.json").read_text())
        self.assertEqual(summary["clips"], dict(invalid=1, missing=1, no_metadata=1, duplicate=1))
        self.assertFalse(list(self.args.output.rglob("*.npz")))

    def test_flat_output_collision(self):
        self.args.metadata.write_text("move_g1_path,move_duration_frames\n"
                                      "g1/csv/240101/same.csv,121\n"
                                      "g1/csv/240102/same.csv,120\n")
        with self.assertRaisesRegex(ValueError, "duplicate output"):
            general.read_metadata(self.args.metadata)
