"""Validate a completed BlindWalk collection and summarize commands and measured walking."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import yaml

from partymimic.dual import read_control
from partymimic.g1_blind_walk.commands import FPS, Segment
from partymimic.g1_blind_walk.recording import rejection_reason

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

LABELS = ("Forward (m/s)", "Lateral (m/s)", "Yaw rate (rad/s)")
RED, BLUE = "#c74334", "#15649e"
SETTLING = FPS // 2


def load_trace(path, n, limits, *, phase_start=None):
    with np.load(path, allow_pickle=False) as d:
        mode, command = read_control(d, path, n)
        if mode != 1 or (command < limits[:, 0]).any() or (command > limits[:, 1]).any():
            raise ValueError(f"{path}: invalid BlindWalk command")
        pos, quat = d["body_pos_w"], d["body_quat_w"]
        joint, actual, action = d["joint_pos"], d["velocity_actual"], d["teacher_action"]
        if (pos.shape != (n, 1, 3) or quat.shape != (n, 1, 4) or joint.shape != (n, 29)
                or actual.shape != (n, 3) or action.shape != (n, 29)):
            raise ValueError(f"{path}: wrong array dimensions")
        trace = np.concatenate((pos[:, 0], quat[:, 0], joint, command, actual, action), 1)
        if phase_start is not None:
            phase = d["gait_phase"]
            if phase.shape != (n, 2) or not np.isfinite(phase).all() or np.any(np.abs(phase) > np.pi + 1e-6):
                raise ValueError(f"{path}: invalid left/right phase")
            # Compare on the circle. The 1 Hz clock runs across file boundaries and through stops.
            t = (phase_start + np.arange(n)) / FPS
            expected = 2 * np.pi * t[:, None] + np.array([0., -np.pi])
            standing = (np.linalg.norm(command[:, :2], axis=1) < .01) & (abs(command[:, 2]) < .01)
            expected[standing] = np.pi
            if np.max(np.abs(np.sin((phase - expected) / 2))) > .001:
                raise ValueError(f"{path}: phase disagrees with command or episode clock")
    reason = rejection_reason(trace)
    if reason:
        raise ValueError(f"{path}: {reason}")
    w, x, y, z = quat[0, 0]
    if np.any(pos[0, 0, :2]) or abs(np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))) > 1e-5:
        raise ValueError(f"{path}: initial xy or yaw not zero")
    return trace


def schedule(meta):
    plans = defaultdict(list)
    with (meta / "segments.csv").open() as f:
        for row in csv.DictReader(f):
            target = tuple(float(row[k]) for k in ("vx", "vy", "wz"))
            segment = Segment(int(row["start"]), int(row["frames"]), int(row["ramp"]),
                              row["kind"], row["style"], target)
            plans[row["path"]].append(segment)
    return plans


def tracking(data):
    if not len(data):
        return {"frames": 0}
    delta = data[:, 3:] - data[:, :3]
    linear = np.linalg.norm(delta[:, :2], axis=1)
    yaw = np.abs(delta[:, 2])
    return dict(frames=len(data), xy_mae_m_s=float(linear.mean()), yaw_mae_rad_s=float(yaw.mean()),
                xy_p95_m_s=float(np.percentile(linear, 95)), yaw_p95_rad_s=float(np.percentile(yaw, 95)))


def motion_checks(path, seg, start, end, data, counts, writer):
    """Screen non-overlapping full seconds within one settled command and one clip."""
    vx, vy, wz = seg.target
    speed = np.hypot(vx, vy)
    if speed >= .2 and wz == 0:
        channel, magnitude = "translation", speed
    elif abs(wz) >= .4 and vx == vy == 0:
        channel, magnitude = "turn", abs(wz)
    else:
        return
    bucket = channel, int(magnitude * 10)
    for t in range(start, end - FPS + 1, FPS):
        measured = data[t:t + FPS, 3:].mean(axis=0)
        counts[bucket][0] += 1
        if channel == "translation":
            stalled = np.linalg.norm(measured[:2]) < .05
        else:
            stalled = abs(measured[2]) < .1
        if stalled:
            counts[bucket][1] += 1
            writer.writerow((path, t, t + FPS, seg.kind, *seg.target, *measured))


def axis_windows(seg, samples, bins):
    """Average within settled seconds so gait oscillations do not hide a stalled or reversed response."""
    axes = np.flatnonzero(seg.target)
    seconds = len(samples) // FPS
    if len(axes) != 1 or not seconds:
        return
    axis = axes[0]
    target = seg.target[axis]
    direction = (("forward", "backward"), ("left", "right"), ("yaw_left", "yaw_right"))[axis][target < 0]
    measured = samples[:seconds * FPS, axis + 3].reshape(seconds, FPS).mean(1) * np.sign(target)
    bucket = int(abs(target) * 20)
    bins[direction, bucket].extend((abs(target), float(v)) for v in measured)


def write_axis_response(path, bins):
    with path.open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(("direction", "min_inclusive", "max_exclusive", "tested_s", "mean_command",
                        "mean_along_command", "mae", "below_25pct_s", "below_25pct_percent"))
        for (direction, bucket), values in sorted(bins.items()):
            command, actual = np.asarray(values).T
            low = int((actual < .25 * command).sum())
            table.writerow((direction, bucket / 20, (bucket + 1) / 20, len(values),
                            command.mean(), actual.mean(), np.abs(command - actual).mean(),
                            low, round(100 * low / len(values), 3)))


def analyze_split(root, out, split, rows, plans, cfg, writer):
    n = cfg["clip_frames"]
    limits = np.array(cfg["command_limits"], np.float32)
    data = np.empty((len(rows), n, 6), np.float32)
    steady = np.zeros((len(rows), n), bool)
    kinds, styles = Counter(), Counter()
    counts = defaultdict(lambda: [0, 0])
    bins = defaultdict(list)
    durations, heights, speeds = [], [], []
    if cfg.get("reset_each_clip"):
        from partymimic.g1_blind_walk_xsoma import events, stopgo
        if Counter(row["mode"] for row in rows) != cfg["mode_counts"][split]:
            raise ValueError(f"{split}: unexpected stop/go quotas")
        cycles, pairs = [], []
        matched_example = None
    for i, row in enumerate(rows):
        path = row["path"]
        phase_start = None
        if cfg.get("teacher") == "xsoma":
            phase_start = int(row["start_frame"]) + cfg["warmup_frames"]
        trace = load_trace(root / path, n, limits, phase_start=phase_start)
        data[i] = trace[:, 36:42]
        heights.append(float(trace[:, 2].min()))
        speeds.append(float(np.abs(np.diff(trace[:, 7:36], axis=0)).max() * FPS))
        cursor = 0
        for seg in plans[path]:
            a, b = seg.interval(n)
            if a != cursor or b <= a:
                raise ValueError(f"{path}: gap or overlap in command schedule")
            cursor = b
            kinds[seg.kind] += b - a
            if seg.start >= 0:  # Count each segment exactly once across file boundaries.
                styles[seg.style] += 1
                durations.append(seg.frames / FPS)
            target_start = max(0, seg.start + seg.ramp)
            if (np.abs(data[i, target_start:b, :3] - seg.target) > 1e-6).any():
                raise ValueError(f"{path}: command does not match schedule")
            start = max(0, seg.start + seg.ramp + SETTLING)
            steady[i, start:b] = True
            motion_checks(path, seg, start, b, data[i], counts, writer)
            axis_windows(seg, data[i, start:b], bins)
        if cursor != n:
            raise ValueError(f"{path}: incomplete schedule")
        if cfg.get("reset_each_clip"):
            rendered, plan = stopgo.render([(s.start, s.target, s.ramp) for s in plans[path]])
            if plan != plans[path] or not np.allclose(rendered, data[i, :, :3], atol=1e-6):
                raise ValueError(f"{path}: inconsistent stop/go ramps")
            if cfg["profile"] == "stopgo" and split == "train" and not events.complete_stops(trace, plan):
                raise ValueError(f"{path}: unfinished long stop")
            cycles.extend(events.measure(path, row["mode"], trace, plan))
            if row["mode"] == "matched_speed":
                pair = events.matched_speed(path, trace, plan)
                pairs.append(pair)
                if matched_example is None and pair["vx"] == .5 and pair["high_vx"] == .8:
                    matched_example = i
    flat = data.reshape(-1, 6)
    print(f"Verified {len(rows)} {split} clips, {len(flat):,} frames.", flush=True)
    write_axis_response(out / f"{split}_axis_response.csv", bins)
    draw(out, split, flat, kinds, durations, heights, speeds)
    example = int(np.argmax(np.std(data[:, :, :3], axis=1).sum(axis=1)))
    preview(out, split, rows[example]["path"], data[example])
    tested, flagged = Counter(), Counter()
    with (out / f"{split}_response_by_speed.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(("command", "min_inclusive", "max_exclusive", "tested_s", "low_response_s", "percent"))
        for (channel, bucket), (total, low) in sorted(counts.items()):
            table.writerow((channel, bucket / 10, (bucket + 1) / 10, total, low, round(100 * low / total, 2)))
            tested[channel] += total
            flagged[channel] += low
    extra = {}
    if cfg.get("reset_each_clip"):
        extra["stopgo"] = events.report(out, split, cycles, pairs)
        if matched_example is not None:
            preview(out, split + "_matched", rows[matched_example]["path"], data[matched_example])
    return dict(**extra, clips=len(rows), frames=len(flat), hours=len(flat) / FPS / 3600,
                envs=len({r["env_id"] for r in rows}), example=rows[example]["path"],
                target_percent={k: round(v * 100 / len(flat), 3) for k, v in kinds.items()},
                zero_command_percent=float(np.mean((flat[:, :3] == 0).all(axis=1)) * 100),
                segment_counts=styles, mean_segment_seconds=float(np.mean(durations)),
                command_min=flat[:, :3].min(0).tolist(), command_max=flat[:, :3].max(0).tolist(),
                min_pelvis_z_m=min(heights), max_joint_speed_rad_s=max(speeds),
                all=tracking(flat), steady=tracking(data[steady]), transient=tracking(data[~steady]),
                tested_seconds=tested, low_response_seconds=flagged)


def draw(out, split, flat, kinds, durations, heights, speeds):
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), layout="constrained")
    fig.suptitle(f"BlindWalk   /   {split}   /   {len(flat)/FPS/3600:.2f} hours", fontsize=17)
    for i, ax in enumerate(axes[0]):
        bound = max(abs(flat[:, i]).max() * 1.2, 1)
        for offset, label, color in [(0, "Command", RED), (3, "Measured", BLUE)]:
            counts, bins = np.histogram(flat[:, i + offset], 90, range=(-bound, bound))
            ax.stairs(counts, bins, color=color, label=label)
        ax.set(xlabel=LABELS[i], ylabel="Frames (log)", yscale="log")
        ax.legend(frameon=False)
    for ax, x, y, xlabel, ylabel in [
        (axes[1, 0], flat[:, 0], flat[:, 1], LABELS[0], LABELS[1]),
        (axes[1, 1], np.hypot(flat[:, 0], flat[:, 1]), flat[:, 2], "Speed (m/s)", LABELS[2]),
    ]:
        hist = ax.hist2d(x, y, bins=60, norm=LogNorm(), cmap="viridis")
        fig.colorbar(hist[3], ax=ax, label="Frames")
        ax.set(xlabel=xlabel, ylabel=ylabel, title="Command coverage")
    axes[1, 2].barh(list(kinds), np.array(list(kinds.values())) * 100 / len(flat), color=BLUE)
    axes[1, 2].set(xlabel="Share of recorded time (%)", title="Target categories")
    for ax, values, label, unit in zip(axes[2], (durations, heights, speeds),
            ("Command duration (s)", "Minimum pelvis height (m)", "Peak joint speed (rad/s)"),
            ("Segments", "Clips", "Clips")):
        ax.hist(values, bins=45, color=BLUE)
        ax.set(xlabel=label, ylabel=unit)
    fig.savefig(out / f"{split}_coverage.png", dpi=130)
    plt.close(fig)


def preview(out, split, path, series):
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True, layout="constrained")
    fig.suptitle(path)
    t = np.arange(len(series)) / FPS
    for i, ax in enumerate(axes):
        ax.plot(t, series[:, i + 3], label="Measured", color=BLUE, lw=1)
        ax.step(t, series[:, i], label="Command", where="post", color=RED, lw=1.5)
        ax.set_ylabel(LABELS[i])
        ax.grid(alpha=.2)
    axes[0].legend(ncol=2)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(out / f"{split}_example.png", dpi=130)
    plt.close(fig)


def analyze(root):
    meta, out = root / "metadata", root / "analysis"
    cfg = yaml.safe_load((meta / "collection_config.yaml").read_text())
    summary = json.loads((meta / "collection_summary.json").read_text())
    with (meta / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    paths = {r["path"] for r in rows}
    files = {str(p.relative_to(root)) for folder in ("motions", "test") for p in (root / folder).glob("*.npz")}
    plans = schedule(meta)
    if len(paths) != len(rows) or paths != files or paths != set(plans):
        raise ValueError("Manifest, segment table and NPZ file list differ")
    out.mkdir(exist_ok=True)
    used = set()
    with (out / "low_response.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("path", "first_frame", "end_exclusive", "kind", "vx", "vy", "wz",
                         "mean_actual_vx", "mean_actual_vy", "mean_actual_wz"))
        for split, count in cfg["required_clips"].items():
            subset = [r for r in rows if r["split"] == split]
            ids = {r["env_id"] for r in subset}
            if ids & used or len(subset) != count:
                raise ValueError("Overlapping worlds or incomplete collection")
            used.update(ids)
            if count:
                summary[split] = analyze_split(root, out, split, subset, plans, cfg, writer)
    result = json.dumps(summary, indent=2, allow_nan=False)
    (out / "statistics.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/xsoma_velocity_basic"))
    analyze(parser.parse_args().root)
