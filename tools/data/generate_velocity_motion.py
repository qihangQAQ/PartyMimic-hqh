"""Collect independent, labelled 50 Hz G1 BlindWalk clips on a CUDA device."""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from partymimic.g1_blind_walk.commands import DURATIONS, FPS, WEIGHTS
from partymimic.g1_blind_walk.config import PHYSICS_DT, POLICY_DIR, load_config
from partymimic.g1_blind_walk.recording import (
    MAX_JOINT_SPEED, MAX_TILT_DEG, MIN_HEIGHT, WARMUP, Recorder, rejection_reason, save_clip,
)
from partymimic.g1_blind_walk.sim import BlindWalkSim


def verify(config, device):
    """Check the GPU teacher against native MuJoCo and the deployed CPU ONNX actor."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from play_blind_walk import BlindWalkPlayback

    cpu = BlindWalkPlayback("onnx")
    gpu = BlindWalkSim(config, 2, device)
    commands = np.array([[0, 0, 0], [1, 0, 0], [-.6, 0, 0], [0, .5, 0], [0, -.5, 0],
                         [0, 0, 1], [0, 0, -1], [1, 0, 1], [.6, -.4, 0], [0, 0, 0]], np.float32)
    sequence = commands.repeat(100, axis=0)
    batch = np.stack((sequence, np.zeros_like(sequence)))
    trace = gpu.rollout(batch)
    if not np.isfinite(trace).all() or trace[:, :, 2].min() < .55:
        raise ValueError("GPU verification failed: invalid state or fall")
    native = []
    for command in torch.from_numpy(sequence):
        native.append(cpu.measured_velocity())
        cpu.step(command[None])

    def avg(v):
        return np.asarray(v).reshape(-1, 100, 3)[:, -50:].mean(axis=1)

    a, b = avg(native), avg(trace[0, :, 39:42])
    print("Last second mean [vx vy yaw_rate] per command:")
    for target, actual_cpu, actual_gpu in zip(commands, a, b):
        print("target", target, " ONNX", actual_cpu.round(3), " Warp", actual_gpu.round(3))
    np.testing.assert_allclose(a, b, atol=.25)
    np.testing.assert_allclose(commands, b, atol=.3)
    before = gpu.qpos[0].clone()
    gpu.reset([1])
    torch.testing.assert_close(gpu.qpos[0], before)
    torch.testing.assert_close(gpu.qpos[1], gpu.home)
    print("Passed native/GPU comparison and partial reset.")


def allocation(args):
    counts = [math.ceil(h * 3600 / args.clip_duration) for h in (args.hours, args.test_hours)]
    test = round(args.num_envs * counts[1] / sum(counts))
    if counts[1]:
        test = min(args.num_envs - 1, max(1, test))
    return counts, [args.num_envs - test, test]


def collect(config, args):
    start = time.monotonic()
    target, worlds = allocation(args)
    n = round(args.clip_duration * FPS)
    root = args.output
    meta = root / "metadata"
    folders = ("motions", "test")
    names = ("train", "test")
    print(f"{args.num_envs} worlds on {torch.cuda.get_device_name(args.device)}. "
          f"Train/test worlds {worlds}, required clips {target}, {n} frames each.", flush=True)
    sim = BlindWalkSim(config, args.num_envs, args.device)
    sim.rollout(np.zeros((args.num_envs, WARMUP, 3), np.float32))
    streams = [Recorder(args.seed, split, local_id)
               for split, count in enumerate(worlds) for local_id in range(count)]
    for folder in (meta, root / folders[0], root / folders[1]):
        folder.mkdir(parents=True)
    settings = {
        "seed": args.seed, "fps": FPS, "physics_dt": PHYSICS_DT, "warmup_frames": WARMUP,
        "worlds": dict(zip(names, worlds)), "required_clips": dict(zip(names, target)), "clip_frames": n,
        "policy_sha256": hashlib.sha256((POLICY_DIR / "exported/policy.pt").read_bytes()).hexdigest(),
        "joint_names": list(config.robot.joint_names), "policy_to_sdk": config.policy_to_sdk.tolist(),
        "command_limits": config.command_limits.tolist(), "target_percent": WEIGHTS,
        "duration_cdf_seconds": DURATIONS, "friction": 1., "min_height": MIN_HEIGHT,
        "max_tilt_deg": MAX_TILT_DEG, "max_joint_speed": MAX_JOINT_SPEED,
    }
    (meta / "collection_config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    accepted = [0, 0]
    rejects = Counter()
    expected = max(math.ceil(t / max(1, w)) for t, w in zip(target, worlds))
    with (
        (meta / "manifest.csv").open("x", newline="") as mf,
        (meta / "segments.csv").open("x", newline="") as sf,
        (meta / "rejected.csv").open("x", newline="") as rf,
    ):
        manifest, segments, rejected = map(csv.writer, (mf, sf, rf))
        manifest.writerow(("path", "split", "env_id", "episode", "start_frame", "frames", "min_z",
                           "max_joint_speed", "xy_error", "yaw_error"))
        segments.writerow(("path", "start", "frames", "ramp", "kind", "style", "vx", "vy", "wz"))
        rejected.writerow(("split", "env_id", "episode", "start_frame", "reason"))
        print(f"Ready after {time.monotonic() - start:.1f}s, warm-up excluded.", flush=True)
        for batch in range(1, 2 * expected + 6):
            tick = time.monotonic()
            commands = np.stack([stream.commands(n) for stream in streams])
            traces = sim.rollout(commands)
            simulated = time.monotonic() - tick
            failed = []
            for i, stream in enumerate(streams):
                split = stream.key[1]
                if accepted[split] >= target[split]:
                    continue
                result = stream.consume(traces[i])
                if result is None:
                    continue
                trace, plan = result
                identity = names[split], i, stream.episode, stream.start
                reason = rejection_reason(trace)
                if reason:
                    failed.append(i)
                    rejected.writerow((*identity, reason))
                    rejects[reason] += 1
                    stream.restart()
                    continue
                path = f"{folders[split]}/blind_{names[split]}_{accepted[split]:06d}.npz"
                save_clip(root / path, trace)
                error = trace[:, 39:42] - trace[:, 36:39]
                manifest.writerow((path, *identity, n, trace[:, 2].min(),
                                   np.abs(np.diff(trace[:, 7:36], axis=0)).max() * FPS,
                                   np.linalg.norm(error[:, :2], axis=1).mean(), np.abs(error[:, 2]).mean()))
                for seg in plan:
                    segments.writerow((path, seg.start, seg.frames, seg.ramp, seg.kind, seg.style, *seg.target))
                stream.start += n
                accepted[split] += 1
            for f in (mf, sf, rf):
                f.flush()
            elapsed = time.monotonic() - tick
            remaining = max(math.ceil((t - a) / max(1, w)) for t, a, w in zip(target, accepted, worlds))
            print(f"Batch {batch}: accepted {accepted}, rejected {dict(rejects)}, "
                  f"{args.num_envs * n / simulated:,.0f} frames/s, {elapsed:.1f}s incl. writes, "
                  f"ETA ~{remaining * elapsed:.0f}s", flush=True)
            if accepted == target:
                break
            if failed:
                sim.reset(failed)
        else:
            raise RuntimeError(f"Exceeded retry budget with {accepted} of {target} clips. Inspect {meta}.")
    result = dict(clips=dict(zip(names, accepted)), rejected=dict(rejects), elapsed_seconds=time.monotonic() - start,
                  peak_torch_gb=torch.cuda.max_memory_allocated() / 1e9)
    (meta / "collection_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check GPU vs ONNX without writing clips")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--hours", type=float, default=50., help="Accepted hours in motions/")
    parser.add_argument("--test_hours", type=float, default=1.2, help="Independent hours in test/ (0 to disable)")
    parser.add_argument("--clip_duration", type=float, default=20., help="Seconds per clip, at least 2 s")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/blind_walk_processed"))
    args = parser.parse_args()
    if not args.verify:
        if (not math.isfinite(args.hours + args.test_hours) or args.hours <= 0 or args.test_hours < 0
                or args.num_envs < 1 + (args.test_hours > 0) or args.seed < 0):
            parser.error("Need positive hours, nonnegative test_hours/seed and at least one world per split")
        frames = args.clip_duration * FPS
        if not math.isfinite(frames) or frames < WARMUP or abs(frames - round(frames)) > 1e-6:
            parser.error("clip_duration must be >= 2 s in 20 ms increments")
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            parser.error(f"Refusing to overwrite {args.output}. Choose an empty output directory.")
    torch.set_num_threads(1)
    wp.config.quiet = True
    wp.init()
    config = load_config()
    # Avoid racing Torch with Warp when reading state and writing targets.
    with torch.cuda.device(args.device), torch.cuda.stream(torch.cuda.ExternalStream(
            wp.get_stream(args.device).cuda_stream, device=args.device)):
        if args.verify:
            verify(config, args.device)
        else:
            collect(config, args)


if __name__ == "__main__":
    main()
