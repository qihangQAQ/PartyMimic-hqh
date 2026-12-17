"""Clip validation, coordinate normalization and continuous per-world buffering."""

import numpy as np

from .commands import FPS, CommandStream

WARMUP = 2 * FPS
MIN_HEIGHT = .50
MAX_TILT_DEG = 55
MAX_JOINT_SPEED = 40.  # rad/s between recorded frames


def rejection_reason(trace):
    if not np.isfinite(trace).all():
        return "nonfinite"
    if trace[:, 2].min() < MIN_HEIGHT:
        return "low_pelvis"
    quat = trace[:, 3:7]
    if np.max(np.abs(np.sum(quat * quat, axis=1) - 1)) > 1e-3:
        return "invalid_quaternion"
    if (1 - 2 * np.sum(quat[:, 1:3] ** 2, axis=1)).min() < np.cos(np.deg2rad(MAX_TILT_DEG)):
        return "pelvis_tilt"
    if np.abs(np.diff(trace[:, 7:36], axis=0)).max() * FPS > MAX_JOINT_SPEED:
        return "joint_jump"
    return None


def local_pose(trace):
    """Transform only global xy and heading. Keep absolute height, roll and pitch."""
    pos = trace[:, :3].copy()
    quat = trace[:, 3:7]
    w, x, y, z = quat[0]
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    c, s = np.cos(yaw), np.sin(yaw)
    pos[:, :2] = (pos[:, :2] - pos[0, :2]) @ np.array([[c, -s], [s, c]])
    c, s = np.cos(yaw / 2), np.sin(yaw / 2)
    w, x, y, z = quat.T
    q = np.column_stack((c*w + s*z, c*x + s*y, c*y - s*x, c*z - s*w)).astype(np.float32)
    # One continuous quaternion branch, including clips that turn through pi.
    sign = np.ones(len(q), np.float32)
    sign[0] = -1 if q[0, 0] < 0 else 1
    sign[1:] = np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)
    q *= np.cumprod(sign)[:, None]
    return pos, q


def save_clip(path, trace):
    pos, quat = local_pose(trace)
    extra = {"gait_phase": trace[:, 71:73]} if trace.shape[1] == 73 else {}
    tmp = path.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.savez(f, fps=np.array([FPS]), control_mode=np.int8(1),
                 body_pos_w=pos[:, None], body_quat_w=quat[:, None], joint_pos=trace[:, 7:36],
                 velocity_command=trace[:, 36:39], velocity_actual=trace[:, 39:42],
                 teacher_action=trace[:, 42:71], **extra)
    tmp.replace(path)


class Recorder:
    """One continuous stream. A failed world can re-warm while others keep walking."""

    def __init__(self, seed, split, world, stream_cls=CommandStream):
        self.key = seed, split, world
        self.episode = 0
        self.stream_cls = stream_cls
        self.stream = stream_cls(*self.key)
        self.start = 0
        self.delay = None

    def restart(self):
        self.episode += 1
        self.stream = self.stream_cls(*self.key, self.episode)
        self.start = 0
        self.delay = np.zeros((WARMUP, 3), np.float32)
        self.pending = None

    def commands(self, frames):
        cmd, self.segments = self.stream.take(frames)
        if self.delay is None:
            return cmd
        # The first WARMUP commands are zero only immediately after a reset.
        delayed = np.concatenate((self.delay, cmd[:-WARMUP]))
        self.delay = cmd[-WARMUP:].copy()
        return delayed

    def consume(self, trace):
        if self.delay is None:
            return trace, self.segments
        ready = None
        if self.pending is not None:
            ready = np.concatenate((self.pending, trace[:WARMUP])), self.pending_segments
        self.pending = trace[WARMUP:].copy()
        self.pending_segments = self.segments
        return ready
