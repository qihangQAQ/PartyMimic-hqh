"""Selection and file integrity checks for the General motion subset tool."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.data import subset_general_motion as subset


class GeneralSubsetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "full"
        self.output = root / "subset"
        self.metadata = root / "seed.csv"
        self.manifest = self.source / "metadata/manifest.csv"
        self.manifest.parent.mkdir(parents=True)
        (self.source / "motions").mkdir()
        self.args = SimpleNamespace(source=self.source, metadata=self.metadata, output=self.output,
                                    hours=900 / subset.FRAMES_PER_HOUR, seed=42, dry_run=False)

    def library(self):
        with self.metadata.open("w", newline="") as f, self.manifest.open("w", newline="") as g:
            info, clips = csv.writer(f), csv.writer(g)
            info.writerow(["move_g1_path", "move_duration_frames", "is_mirror", "package", "category",
                           "content_type_of_movement", "content_name"])
            clips.writerow(["move_g1_path", "source_frames", "file", "frames", "control_mode", "status"])
            for i in range(12):
                package = "Dances" if i < 6 else "Sport"
                for mirror in (False, True):
                    if i == 11 and mirror:
                        continue
                    suffix = "_M" if mirror else ""
                    name = f"take_{i}{suffix}"
                    content = "rare" if i == 0 else "common"
                    path, file = f"g1/csv/01/{name}.csv", f"motions/{name}.npz"
                    info.writerow([path, 143, mirror, package, package, "move", content + suffix])
                    clips.writerow([path, 143, file, 60, 0, "motions"])
                    np.savez(self.source / file, fps=[50], control_mode=0, joint_pos=np.zeros((60, 29)),
                             body_pos_w=np.zeros((60, 1, 3)), body_quat_w=np.tile([1, 0, 0, 0], (60, 1, 1)))
            clips.writerow(["short.csv", 5, "short/short.npz", 2, 0, "short"])
        return subset.read_clips(self.manifest, self.metadata)

    def test_balanced_repeatable_selection(self):
        clips = self.library()
        selected = subset.select(clips, 900, 42)
        self.assertEqual(selected, subset.select(clips, 900, 42))
        self.assertEqual(len(selected), 15)
        self.assertEqual({c.group for c in selected}, {c.group for c in clips})
        self.assertEqual(sum(c.content == "rare" for c in selected), 2)
        self.assertLessEqual(abs(sum(-1 if c.mirror else 1 for c in selected)), 1)
        self.assertEqual(len({c.group for c in subset.select(clips, 360, 42)}), 6)
        self.assertEqual(set(subset.select(clips, 1380, 42)), set(clips))
        with self.assertRaisesRegex(ValueError, "source duration"):
            subset.select(clips, 1381, 42)

    def test_different_lengths_and_unpaired_recordings(self):
        from dataclasses import replace

        clips = self.library()
        clips = [replace(c, frames=61) if c.mirror else c for c in clips]
        for budget in (720, 721, 780, 781, 960, 1100):
            selected = subset.select(clips, budget, 42)
            self.assertLessEqual(sum(c.frames for c in selected), budget)
            self.assertEqual(len({c.group for c in selected}), 12)

    def test_links_and_reports(self):
        self.library()
        self.args.dry_run = True
        preview = subset.build(self.args)
        self.assertFalse(self.output.exists())
        self.args.dry_run = False
        self.assertEqual(subset.build(self.args), preview)
        links = list((self.output / "motions").glob("*.npz"))
        self.assertEqual(len(links), 15)
        for link in links:
            self.assertTrue(link.is_symlink())
            self.assertTrue(link.samefile(self.source / "motions" / link.name))
        self.assertEqual(json.loads((self.output / "analysis/summary.json").read_text()), preview)
        self.assertTrue((self.output / "analysis/distribution.png").is_file())
        self.assertEqual(len(subset.read_clips(self.output / "metadata/manifest.csv", self.metadata)), 15)
        self.assertEqual(subset.build(self.args), preview)
        self.args.seed = 0
        with self.assertRaisesRegex(ValueError, "overwrite"):
            subset.build(self.args)

    def test_invalid_clip_never_publishes_partial_library(self):
        self.library()
        np.savez(self.source / "motions/take_11.npz", control_mode=1)
        with self.assertRaisesRegex(ValueError, "take_11.npz"):
            subset.build(self.args)
        self.assertFalse(self.output.exists())
        self.assertEqual(len(list((self.source / "motions").glob("*.npz"))), 23)
