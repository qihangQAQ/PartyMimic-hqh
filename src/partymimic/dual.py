"""G1 sparse5_velocity task. Training clips have one fixed mode, shared by all their frames."""

from __future__ import annotations

import numpy as np
import torch

from .rotations import mv3, yaw_mat

INTERFACE = "sparse5_velocity"
COMMAND_DIM = 5  # vx, vy, yaw rate, motion mask, velocity mask
MODES = ("general", "velocity")


def command(velocity: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
    """Construct mutually exclusive commands. mode has shape velocity.shape[:-1]."""
    vel = (mode == 1).unsqueeze(-1)
    return torch.cat((torch.where(vel, velocity, 0.0), (~vel).float(), vel.float()), -1)


def read_control(d, path, n):
    """Read task fields from a 50 Hz NPZ. One immutable mode per clip."""
    tag = d.get("control_mode")
    if tag is None or tag.size != 1 or tag.item() not in (0, 1):
        raise ValueError(f"{path}: expected scalar control_mode 0 (general) or 1 (velocity)")
    if d["fps"].item() != 50 or n < 2:
        raise ValueError(f"{path}: expected a 50 Hz clip with at least two frames")
    if tag.item() == 0:
        return 0, None
    if "velocity_command" not in d.files:
        raise ValueError(f"{path}: missing velocity_command")
    v = np.asarray(d["velocity_command"], dtype=np.float32)
    if v.shape != (n, 3) or not np.isfinite(v).all():
        raise ValueError(f"{path}: expected finite velocity_command [{n}, 3], got {v.shape}")
    return 1, v


def split_count(total, ratio):
    n = round(total * ratio)
    if 0 < ratio < 1:
        if total < 2:
            raise ValueError("Mixed training needs at least two environments and two policy samples")
        n = min(total - 1, max(1, n))
    return total - n, n


class TrainingPools:
    """Fixed env ranges, general first. All reset operations have static shapes for CUDA graphs."""

    def __init__(self, motion, num_envs, ratio, horizon):
        self.counts = split_count(num_envs, ratio)
        self.velocity = torch.arange(num_envs, device=motion.device) >= self.counts[0]
        # Every reset provides at least one valid start for the H-step imagined rollout.
        last = motion.clip_end[motion.bin_clip] - horizon
        self.last = last
        self.groups = []
        for mode, count in enumerate(self.counts):
            clips = motion.control_mode == mode
            frames = int(motion.clip_len[clips].sum())
            bins = torch.where(clips[motion.bin_clip] & (motion.bin_start <= last))[0]
            print(f"{MODES[mode]}: {int(clips.sum())} clips, {frames} frames ({frames / 50:.1f}s), "
                  f"{len(bins)} reset bins, {count} envs", flush=True)
            if count:
                if not len(bins):
                    raise ValueError(f"No {MODES[mode]} clip with at least {horizon + 1} frames")
                self.groups.append((mode, count, bins))

    def sample(self, env, n, env_ids, gate):
        m = env.motion
        vel = self.velocity if env_ids is None else self.velocity[env_ids]
        adaptive = env.alloc.bin_probs() if env.alloc is not None and env.alloc_lambda > 0 else None
        mixed = torch.zeros_like(env.bin_G) if env.alloc is not None else None
        failure = None
        if env.fail_reset > 0:
            failure = torch.zeros_like(env.bin_fail).index_add_(0, env.bin_prev, env.bin_fail)
        selected = torch.zeros(n, dtype=torch.long, device=env.device)
        for mode, count, idx in self.groups:
            # Each term is normalized inside its pool, including failure and allocation weights.
            uniform = torch.ones_like(idx, dtype=torch.float32) / len(idx)
            def normalize(x, fallback):
                total = x.sum()
                return torch.where(total > 0, x / total.clamp(min=1e-20), fallback)

            floor = uniform if env.div_p is None else normalize(env.div_p[idx], uniform)
            soft = torch.softmax(-25 * env.bin_G[idx] / env.G_max, 0)
            old = env.bin_w_avg[idx]
            avg = normalize(old, uniform).lerp(soft, 0.001)
            if gate is None:
                env.bin_w_avg[idx] = avg
            else:
                env.bin_w_avg[idx] = torch.where((gate & (vel == mode)).any(), avg, old)
            p = 0.5 * floor + 0.4 * soft + 0.1 * avg
            if adaptive is not None:
                alloc_p = normalize(adaptive[idx], floor)
                if not env.alloc_last:
                    p = floor.lerp(alloc_p, env.alloc_lambda)
            if failure is not None:
                p = p.lerp(normalize(failure[idx], p), env.fail_reset)
            if adaptive is not None and env.alloc_last:
                p = p.lerp(alloc_p, env.alloc_lambda)
            if mixed is not None:
                mixed[idx] = p * (count / env.N)
            draw = idx[torch.multinomial(p, n, replacement=True)]
            selected = torch.where(vel == mode, draw, selected)
        if mixed is not None:
            env.alloc.record_mixed(mixed)
        start = m.bin_start[selected]
        span = (self.last[selected] - start + 1).clamp(max=50)
        return start + (torch.rand(n, device=env.device) * span).long(), selected


def heading_xy(S):
    """Robot root linear velocity in the yaw-only frame, in m/s."""
    _, R, v, *_ = S
    return mv3(yaw_mat(R).transpose(-1, -2), v)[..., :2]


def velocity_errors(S, cmd):
    """Monitoring only. Linear velocity in robot heading coordinates and derivative of heading."""
    _, R, _, w, *_ = S
    xy = heading_xy(S)
    x, y, z = R[..., :, 0].unbind(-1)
    yaw_rate = w[..., 2] - z * (x * w[..., 0] + y * w[..., 1]) / (x.square() + y.square()).clamp_min(1e-6)
    return (xy - cmd[..., :2]).norm(dim=-1), (yaw_rate - cmd[..., 2]).abs()


METRICS = [f"{name}_{key}" for name in MODES
           for key in ("share", "ep_len", "ep_ret", "term_frac", "body_err_m")] + ["vel_xy_err", "vel_yaw_err"]


def step_stats(env, out, state, max_reward):
    """Device-side sums, before resetting completed episodes. Never used in the objective."""
    frames = out["f"]
    vel = env.motion.control_mode[env.motion.clip_id[frames]].bool()
    length = env.ep_step.float()
    score = env.ep_ret / (length * max_reward)
    body = out["terms"]["e_body_pos"].sqrt()
    lin, yaw = velocity_errors(state, env.motion.velocity_command[frames])
    sums = []
    for select in (~vel, vel):
        done = select & out["done"]
        sums.extend((select.sum(), done.sum(), (done * length).sum(), (done * score).sum(),
                     (select & out["term"]).sum(), torch.where(select, body, 0.0).sum()))
    sums.extend((torch.where(vel, lin, 0.0).sum(), torch.where(vel, yaw, 0.0).sum()))
    return torch.stack(sums)


def summarize(steps):
    values = torch.stack(steps).sum(0).tolist()
    def ratio(total, count):
        return total / count if count else float("nan")

    result = []
    for start in (0, 6):
        n, done, length, score, failed, body = values[start:start + 6]
        result.extend((ratio(n, values[0] + values[6]), ratio(length, done), ratio(score, done),
                       ratio(failed, done), ratio(body, n)))
    result.extend((ratio(values[-2], values[6]), ratio(values[-1], values[6])))
    return dict(zip(METRICS, result))
