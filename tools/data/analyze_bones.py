"""Check prepared G1 clips one at a time and plot per-frame command distributions.

  python tools/data/analyze_bones.py [--out data/bones_processed] [--plots 8 --seed 0]

The joint histograms in velocity_distribution.npz include underflow and overflow cells per axis.
Index i corresponds to searchsorted(edges, value, side="right"). The plots show interior cells.
"""

import argparse
import csv
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from rich.progress import track

from partymimic.dual import read_control

if __package__:
    from .classify_bones import DEFAULT_OUT, MODES, save_json
else:
    from classify_bones import DEFAULT_OUT, MODES, save_json

AXES = ("vx (m/s)", "vy (m/s)", "wz (rad/s)")
DIRECTIONS = ("forward", "forward_left", "left", "backward_left", "backward", "backward_right",
              "right", "forward_right")


class Distribution:
    """Frame-weighted running moments and joint histogram. No concatenation across clips."""

    def __init__(self, edges):
        self.edges = edges
        self.hist = np.zeros(tuple(len(e) + 1 for e in edges), dtype=np.int64)
        self.lo = np.full(3, np.inf)
        self.hi = np.full(3, -np.inf)
        self.total = np.zeros(3)
        self.squares = np.zeros(3)
        self.frames = 0
        self.coverage = Counter()

    def add(self, command, args):
        c = command.astype(np.float64)
        self.frames += len(c)
        self.lo = np.minimum(self.lo, c.min(0))
        self.hi = np.maximum(self.hi, c.max(0))
        self.total += c.sum(0)
        self.squares += (c * c).sum(0)
        indices = tuple(np.searchsorted(e, values, side="right") for e, values in zip(self.edges, c.T))
        np.add.at(self.hist, indices, 1)
        speed = np.linalg.norm(c[:, :2], axis=1)
        turn = np.abs(c[:, 2])
        near_zero = (speed < 0.05) & (turn < 0.1)
        abnormal = (speed > args.max_speed) | (turn > args.max_yaw_rate)
        self.coverage.update(exact_zero=int(np.all(c == 0, axis=1).sum()), near_zero=int(near_zero.sum()),
                             low_translation=int(((speed < 0.2) & ~near_zero & (turn < 0.1)).sum()),
                             turning_in_place=int(((speed < 0.2) & (turn >= 0.1)).sum()),
                             abnormal=int(abnormal.sum()))
        return int(abnormal.sum())

    def report(self):
        if not self.frames:
            return {"frames": 0}
        mean = self.total / self.frames
        return {"frames": self.frames, "min": self.lo.tolist(), "max": self.hi.tolist(), "mean": mean.tolist(),
                "std": np.sqrt(np.maximum(0, self.squares / self.frames - mean**2)).tolist(),
                "coverage_frames": self.coverage,
                "coverage_fraction": {k: n / self.frames for k, n in self.coverage.items()}}


def motion_type(family, command):
    # Mirrored clips can have the very same direction codes as their originals.
    if family in ("stand", "weight_shift"):
        return family
    if family in ("walking_turn", "in_place_turn"):
        yaw = command[:, 2].sum() / 50
        direction = "mixed" if abs(yaw) < 0.1 else "left" if yaw > 0 else "right"
        return f"{family}_{direction}"
    x, y = command[:, :2].T
    moving = np.hypot(x, y) >= 0.1
    if not moving.any():
        return "walk_low_displacement"
    angles = np.arctan2(y[moving], x[moving])
    sectors = np.floor(angles * 4 / np.pi + 0.5).astype(int) % 8
    return DIRECTIONS[np.bincount(sectors).argmax()]


def read_clip(path, expected_mode, expected_frames):
    with np.load(path, allow_pickle=False) as data:
        joints = data["joint_pos"]
        n = len(joints)
        mode, cmd = read_control(data, str(path), n)
        if mode != expected_mode or n != expected_frames:
            raise ValueError(f"expected mode {expected_mode}, T={expected_frames}, got {mode}, T={n}")
        pos, quat = data["body_pos_w"], data["body_quat_w"]
        for a, shape in ((joints, (n, 29)), (pos, (n, 1, 3)), (quat, (n, 1, 4))):
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"expected finite {shape}, got {a.shape}")
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-4):
            raise ValueError("invalid quaternion norm")
        raw = None
        if mode:
            raw = data["velocity_command_raw"]
            if raw.shape != (n, 3) or not np.isfinite(raw).all():
                raise ValueError("invalid raw command shape or NaN/Inf")
        elif "velocity_command" in data.files or "velocity_command_raw" in data.files:
            raise ValueError("unexpected velocity fields for general")
        return n, raw, cmd, np.abs(np.gradient(joints, 1 / 50, axis=0)).max()


def plot(figures, distributions, samples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    smooth = distributions["smoothed"]
    for i, ax in enumerate(axes[0]):
        for key, stats in distributions.items():
            counts = stats.hist.sum(axis=tuple(j for j in range(3) if j != i))
            ax.stairs(counts[1:-1], stats.edges[i], label=key)
        ax.set(xlabel=AXES[i], ylabel="Frames")
        ax.legend()
    for ax, (i, j) in zip(axes[1], [(0, 1), (0, 2), (1, 2)]):
        h = smooth.hist.sum(axis=3 - i - j)[1:-1, 1:-1]
        mesh = ax.pcolormesh(smooth.edges[i], smooth.edges[j], h.T, norm=LogNorm(vmin=1, vmax=max(2, h.max())))
        ax.set(xlabel=AXES[i], ylabel=AXES[j])
        fig.colorbar(mesh, ax=ax, label="Frames")
    fig.savefig(figures / "distribution.png", dpi=140)
    plt.close(fig)
    for index, path in enumerate(samples):
        with np.load(path) as data:
            raw, cmd = data["velocity_command_raw"], data["velocity_command"]
            times = np.arange(len(cmd)) / data["fps"].item()
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 6), layout="constrained")
        fig.suptitle(path.stem)
        for i, ax in enumerate(axes):
            ax.plot(times, raw[:, i], label="Raw", color="0.62", lw=1)
            ax.plot(times, cmd[:, i], label="Command", color="#006699", lw=1.8)
            ax.set_ylabel(AXES[i])
            ax.grid(alpha=0.25)
        axes[0].legend()
        axes[-1].set_xlabel("Time (s)")
        fig.savefig(figures / f"sample_{index:02d}.png", dpi=135)
        plt.close(fig)


def analyze(args):
    stats = args.out / "analysis/statistics"
    config = json.loads((args.out / "metadata/preparation.json").read_text())
    with (args.out / "metadata/classification.csv").open(encoding="utf-8", newline="") as f:
        catalog = {r["move_g1_path"]: (int(r["control_mode"]), r["family"], r["content_name"],
                                      int(r["source_frames"])) for r in csv.DictReader(f)}
    bounds = (args.max_speed, args.max_speed, args.max_yaw_rate)
    edges = [np.linspace(-b, b, 81) for b in bounds]
    distributions = {key: Distribution(edges) for key in ("raw", "smoothed")}
    status, clips, frames, types, phases, issues = (Counter() for _ in range(6))
    velocity_paths, listed = [], set()
    with (stats / "preparation.csv").open(encoding="utf-8", newline="") as src, \
            (stats / "checks.csv").open("w", newline="", encoding="utf-8") as dst:
        writer = csv.writer(dst)
        writer.writerow(["source", "mode", "frames", "type", "warnings", "error"])
        for row in track(csv.DictReader(src), total=sum(config["target_clips"]), description="Check NPZs"):
            source = row["move_g1_path"]
            status[row["status"]] += 1
            if row["status"] not in ("written", "resumed", "short"):
                writer.writerow([source, "", "", "", "", row["status"] + " " + row["detail"]])
                issues[row["status"]] += 1
                continue
            path = args.out / row["file"]
            short = row["status"] == "short"
            if not short:
                listed.add(path.name)
            try:
                mode, family, name, n_src = catalog[source]
                expected = int(np.floor((n_src - 1) * 50 / config["fps_in"] + 1e-8)) + 1
                n, raw, cmd, peak = read_clip(path, mode, expected)
            except (OSError, KeyError, EOFError, ValueError, IndexError, zipfile.BadZipFile) as exc:
                issues["invalid_npz"] += 1
                writer.writerow([source, "", "", "", "", str(exc)])
                continue
            warnings = []
            if short:
                warnings.append("too_short_for_horizon_32")
            if peak > 25:
                warnings.append("joint_speed_gt_25_rad_s")
            kind = ""
            if not short:
                clips[MODES[mode]] += 1
                frames[MODES[mode]] += n
                if mode:
                    for key, values in (("raw", raw), ("smoothed", cmd)):
                        if distributions[key].add(values, args):
                            warnings.append(key + "_speed_outlier")
                    velocity_paths.append(path)
                    kind = motion_type(family, cmd)
                    types[kind] += 1
                    for phase in ("start", "loop", "stop"):
                        if f"_{phase}_" in name:
                            phases[phase] += 1
            issues.update(warnings)
            writer.writerow([source, MODES[mode], n, kind, "|".join(warnings), ""])
        for path in (args.out / "motions").glob("*.npz"):
            if path.name not in listed:
                issues["unlisted_npz"] += 1
                writer.writerow([path.name, "", "", "", "", "unlisted_npz"])
    samples = random.Random(args.seed).sample(velocity_paths, min(args.plots, len(velocity_paths)))
    summary = {"metadata_clips": len(catalog), "target": dict(zip(MODES, config["target_clips"])),
               "preparation": status, "valid_training_clips": clips, "frames": frames,
               "hours": {k: v / 50 / 3600 for k, v in frames.items()}, "issues_by_clip": issues,
               "velocity_types": types, "walking_phases": phases, "axes": AXES,
               "thresholds": {"near_zero": "speed < 0.05 and abs(wz) < 0.1",
                              "low_translation": "0.05 <= speed < 0.2 and abs(wz) < 0.1",
                              "turning_in_place": "speed < 0.2 and abs(wz) >= 0.1",
                              "max_speed": args.max_speed, "max_yaw_rate": args.max_yaw_rate},
               "velocity": {k: s.report() for k, s in distributions.items()}, "samples": [p.name for p in samples]}
    save_json(stats / "quality.json", summary)
    np.savez_compressed(stats / "velocity_distribution.npz", vx_edges=edges[0], vy_edges=edges[1], wz_edges=edges[2],
                        **{k: s.hist for k, s in distributions.items()})
    if velocity_paths:
        plot(args.out / "analysis/figures", distributions, samples)
    print(f"Valid training clips: {dict(clips)}. Issues: {dict(issues)}. See {stats / 'quality.json'}")
    if sum(config["target_clips"]) != sum(clips.values()) + status["short"] or any(
        issues[k] for k in ("invalid_npz", "unlisted_npz", "duplicate", "no_metadata", "missing", "invalid")
    ):
        raise SystemExit("Incomplete or inconsistent dataset. See checks.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--plots", type=int, default=8, help="random velocity traces")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-speed", type=float, default=3.0, help="flag planar speeds above this value (m/s)")
    parser.add_argument("--max-yaw-rate", type=float, default=6.0, help="flag absolute yaw rates above this (rad/s)")
    args = parser.parse_args()
    if args.plots < 0 or not all(0 < v < np.inf for v in (args.max_speed, args.max_yaw_rate)):
        parser.error("Expected nonnegative --plots and positive speed thresholds")
    analyze(args)
