"""Collect independent, labelled 50 Hz G1 BlindWalk clips on a CUDA device."""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from partymimic.g1.g1_constants import G1_JOINT_NAMES
from partymimic.g1_blind_walk.commands import DURATIONS, FPS, WEIGHTS, CommandStream, XSomaBasicStream
from partymimic.g1_blind_walk.config import PHYSICS_DT, POLICY_DIR, load_config
from partymimic.g1_blind_walk.recording import (
    MAX_JOINT_SPEED, MAX_TILT_DEG, MIN_HEIGHT, WARMUP, Recorder, rejection_reason, save_clip,
)
from partymimic.g1_blind_walk.sim import BlindWalkSim
from partymimic.g1_blind_walk_xsoma import config as xsoma
from partymimic.g1_blind_walk_xsoma import events, stopgo
from partymimic.g1_blind_walk_xsoma.batch import XSomaBatchSim


def verify_xsoma(device):
    """Compare the same commanded motion in native MuJoCo and MuJoCo Warp."""
    from partymimic.g1_blind_walk_xsoma.sim import XSomaSim
    from partymimic.g1_blind_walk.sim import measured_velocity

    cpu = XSomaSim()
    gpu = XSomaBatchSim(xsoma.CHECKPOINT, 2, device)
    targets = np.array([[0, 0, 0], [.8, 0, 0], [.55, .2, -.5], [0, .5, 0],
                        [0, 0, 1], [-.6, 0, 0], [0, 0, 0]], np.float32)
    commands = targets.repeat(100, axis=0)
    batch = np.stack((commands, np.zeros_like(commands)))
    trace = np.concatenate((gpu.rollout(batch[:, :173]), gpu.rollout(batch[:, 173:])), axis=1)
    if not np.isfinite(trace).all() or trace[:, :, 2].min() < .55:
        raise ValueError("Invalid state or fall in XSoma GPU verification")
    native = []
    for i, command in enumerate(torch.from_numpy(commands)):
        q, v = (torch.from_numpy(x).float()[None] for x in (cpu.data.qpos, cpu.data.qvel))
        native.append(measured_velocity(q, v)[0].numpy())
        cpu.step(command[None])
        if i == 0:
            np.testing.assert_allclose(trace[0, 0, 42:71], cpu.last_action[0].numpy(), atol=1e-4)
    phase = cpu.policy.gait_phase(torch.from_numpy(commands), torch.arange(len(commands)))
    np.testing.assert_allclose(trace[0, :, 71:], phase.numpy(), atol=2e-5)
    a = np.asarray(native).reshape(-1, 100, 3)[:, -50:].mean(1)
    b = trace[0, :, 39:42].reshape(-1, 100, 3)[:, -50:].mean(1)
    for target, actual_cpu, actual_gpu in zip(targets, a, b):
        print("target", target, "native", actual_cpu.round(3), "Warp", actual_gpu.round(3))
    np.testing.assert_allclose(a, b, atol=.1)
    before = gpu.qpos[0].clone()
    gpu.reset([1])
    torch.testing.assert_close(gpu.qpos[0], before)
    torch.testing.assert_close(gpu.qpos[1], gpu.home)
    assert gpu.frame.tolist() == [len(commands), 0] and not gpu.last_action[1].any()
    print("Passed XSoma native/GPU comparison, clock continuity and partial reset.")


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
    independent = args.profile != "basic"
    print(f"{args.num_envs} worlds on {torch.cuda.get_device_name(args.device)}. "
          f"Train/test worlds {worlds}, required clips {target}, {n} frames each.", flush=True)
    if args.teacher == "xsoma":
        sim = XSomaBatchSim(xsoma.CHECKPOINT, args.num_envs, args.device)
        stream_cls = XSomaBasicStream
        weights = stream_cls.weights
        checkpoint = xsoma.CHECKPOINT
        teacher = dict(physics_dt=xsoma.PHYSICS_DT, joint_names=G1_JOINT_NAMES, policy_to_sdk=list(range(29)),
                       command_limits=stream_cls.limits, friction=.8, floor_friction=.7, gait_hz=1.,
                       gait_phase="left,right in radians", profile=args.profile, weights="avg")
    else:
        sim = BlindWalkSim(config, args.num_envs, args.device)
        stream_cls = CommandStream
        weights = WEIGHTS
        checkpoint = POLICY_DIR / "exported/policy.pt"
        teacher = dict(physics_dt=PHYSICS_DT, joint_names=list(config.robot.joint_names),
                       policy_to_sdk=config.policy_to_sdk.tolist(), command_limits=config.command_limits.tolist(),
                       friction=1.)
    warmup = np.zeros((args.num_envs, WARMUP, 3), np.float32)
    sim.rollout(warmup)
    if independent:
        pending = [deque(range(count)) for count in target]
        attempts = Counter()
        modes = [["phase_sweep"] * count for count in target]
        schedule = dict(reset_each_clip=True)
        if args.profile == "stopgo":
            modes = [stopgo.modes(args.seed, split, count) for split, count in enumerate(target)]
            schedule.update(mode_weights=stopgo.WEIGHTS, train_step_phase_frames={
                "left": list(stopgo.LEFT_PHASE), "right": list(stopgo.RIGHT_PHASE)},
                test_phase="free", rapid_phase="free", smooth_start_phase="free",
                train_stop_check=dict(min_zero_s=1.5, trailing_s=.3, max_xy_m_s=.05, max_yaw_rad_s=.1))
        schedule["mode_counts"] = {name: dict(Counter(m)) for name, m in zip(names, modes)}
    else:
        streams = [Recorder(args.seed, split, local_id, stream_cls)
                   for split, count in enumerate(worlds) for local_id in range(count)]
        schedule = dict(target_percent=weights, duration_cdf_seconds=DURATIONS)
    for folder in (meta, root / folders[0], root / folders[1]):
        folder.mkdir(parents=True)
    settings = {
        "seed": args.seed, "fps": FPS, "warmup_frames": WARMUP, "teacher": args.teacher, **teacher,
        "worlds": dict(zip(names, worlds)), "required_clips": dict(zip(names, target)), "clip_frames": n,
        "checkpoint": checkpoint.name, "policy_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        **schedule, "min_height": MIN_HEIGHT,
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
        extra = ("mode", "attempt") if independent else ()
        manifest.writerow(("path", "split", "env_id", "episode", "start_frame", "frames", "min_z",
                           "max_joint_speed", "xy_error", "yaw_error", *extra))
        segments.writerow(("path", "start", "frames", "ramp", "kind", "style", "vx", "vy", "wz"))
        rejected.writerow(("split", "env_id", "episode", "start_frame", "reason",
                           *(("index", "mode", "attempt") if independent else ())))
        print(f"Ready after {time.monotonic() - start:.1f}s, warm-up excluded.", flush=True)
        for batch in range(1, 2 * expected + 6):
            tick = time.monotonic()
            if independent:
                # Keep the same quota slot after rejection. Train and test never share a world.
                if batch > 1:
                    sim.reset()
                    sim.rollout(warmup)
                commands = np.zeros((args.num_envs, n, 3), np.float32)
                jobs = {}
                for i in range(args.num_envs):
                    split = int(i >= worlds[0])
                    if not pending[split]:
                        continue
                    idx = pending[split].popleft()
                    mode = modes[split][idx]
                    attempt = attempts[split, idx]
                    if mode == "phase_sweep":
                        commands[i], plan = stopgo.phase_sweep(idx)
                    else:
                        commands[i], plan = stopgo.plan(args.seed, split, idx, attempt, mode)
                    jobs[i] = (split, idx, plan, (mode, attempt))
            else:
                commands = np.stack([stream.commands(n) for stream in streams])
            traces = sim.rollout(commands)
            simulated = time.monotonic() - tick
            failed = []
            for i, trace in enumerate(traces):
                if independent:
                    if i not in jobs:
                        continue
                    split, idx, plan, extra = jobs[i]
                    identity = names[split], i, batch - 1, 0
                else:
                    stream = streams[i]
                    split = stream.key[1]
                    if accepted[split] >= target[split]:
                        continue
                    result = stream.consume(trace)
                    if result is None:
                        continue
                    trace, plan = result
                    identity = names[split], i, stream.episode, stream.start
                    idx = accepted[split]
                reason = rejection_reason(trace)
                if not reason and args.profile == "stopgo" and split == 0 and not events.complete_stops(trace, plan):
                    reason = "unsettled_long_stop"
                if reason:
                    failed.append(i)
                    rejected.writerow((*identity, reason, *((idx, *extra) if independent else ())))
                    rejects[reason] += 1
                    if independent:
                        attempts[split, idx] += 1
                        pending[split].append(idx)
                    else:
                        stream.restart()
                    continue
                prefix = "stopgo" if independent else "blind"
                path = f"{folders[split]}/{prefix}_{names[split]}_{idx:06d}.npz"
                save_clip(root / path, trace)
                error = trace[:, 39:42] - trace[:, 36:39]
                manifest.writerow((path, *identity, n, trace[:, 2].min(),
                                   np.abs(np.diff(trace[:, 7:36], axis=0)).max() * FPS,
                                   np.linalg.norm(error[:, :2], axis=1).mean(), np.abs(error[:, 2]).mean(), *extra))
                for seg in plan:
                    segments.writerow((path, seg.start, seg.frames, seg.ramp, seg.kind, seg.style, *seg.target))
                if not independent:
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
            if failed and not independent:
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
    parser.add_argument("--teacher", choices=("xsoma", "unitree"), default="xsoma")
    parser.add_argument("--profile", choices=("basic", "phase_sweep", "stopgo"), default="basic")
    parser.add_argument("--verify", action="store_true", help="Check GPU vs native playback without writing clips")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--hours", type=float, help="Accepted hours in motions/")
    parser.add_argument("--test_hours", type=float, help="Independent hours in test/ (0 to disable)")
    parser.add_argument("--clip_duration", type=float, default=20., help="Seconds per clip, at least 2 s")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    use_xsoma = args.teacher == "xsoma"
    if args.profile != "basic" and (not use_xsoma or args.clip_duration != 20):
        parser.error("Stop/go collection uses the XSoma teacher and full 20 s clips")
    if args.profile == "phase_sweep":
        if args.hours not in (None, .5) or args.test_hours not in (None, 0):
            parser.error("phase_sweep requires exactly 90 pilot clips and no test pool")
        args.hours, args.test_hours = .5, 0
        args.output = args.output or Path("data/xsoma_velocity_stopgo_pilot")
    if args.profile == "stopgo":
        args.output = args.output or Path("data/xsoma_velocity_stopgo")
    if args.hours is None:
        args.hours = 10. if args.profile == "stopgo" else 50.
    if args.test_hours is None:
        args.test_hours = .5 if args.profile == "stopgo" else 1.2
    if args.output is None:
        args.output = Path("data/xsoma_velocity_basic" if use_xsoma else "data/blind_walk_processed")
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
    config = None if use_xsoma else load_config()
    # Avoid racing Torch with Warp when reading state and writing targets.
    with wp.ScopedDevice(args.device), torch.cuda.device(args.device), torch.cuda.stream(torch.cuda.ExternalStream(
            wp.get_stream(args.device).cuda_stream, device=args.device)):
        if args.verify and use_xsoma:
            verify_xsoma(args.device)
        elif args.verify:
            verify(config, args.device)
        else:
            collect(config, args)


if __name__ == "__main__":
    main()
