"""Shared MuJoCo sidebar for recorded and live G1 velocities in the pelvis heading frame."""

import math

import mujoco
import numpy as np


HISTORY_SECONDS = 10
CHANNELS = (("Vx   Forward", "m/s"), ("Vy   Lateral", "m/s"), ("Yaw rate", "rad/s"))
BACKGROUND = (0.055, 0.075, 0.105, 1.0)
RED = (1.0, 0.32, 0.34)
BLUE = (0.25, 0.65, 1.0)
WHITE = (0.92, 0.95, 1.0)


def step_line(times, values):
    """One horizontal segment per held command, with a vertical edge at each change."""
    changed = np.r_[True, values[1:] != values[:-1]]
    x = np.repeat(times[changed], 2)[1:]
    if x[-1] < times[-1]:
        x = np.append(x, times[-1])
    return x, np.repeat(values[changed], 2)[:len(x)]


def draw_bar(rect, context, label, *readouts):
    """Draw a left label and one or more right-aligned (text, color) pairs."""
    mujoco.mjr_rectangle(rect, *BACKGROUND)
    pad = context.charHeight * 0.6
    y = (rect.height - context.charHeight) / (2 * rect.height)
    right = rect.width
    for text, color in reversed(readouts):
        right -= pad + sum(context.charWidth[ord(c)] for c in text)
        mujoco.mjr_text(mujoco.mjtFont.mjFONT_NORMAL, text, context, right / rect.width, y, *color)
    if sum(context.charWidth[ord(c)] for c in label) + 2 * pad <= right:
        mujoco.mjr_text(mujoco.mjtFont.mjFONT_NORMAL, label, context, pad / rect.width, y, *WHITE)


def draw_layout(width, height, scene, context, top, bottom):
    """Render the tracked robot and control hints, returning the sidebar viewport."""
    scale = 150 if width >= 1150 and height >= 680 else 100
    if context.fontScale != scale:
        mujoco.mjr_changeFont(scale, context)
    left = round(width * 0.65)
    bar = int(context.charHeight * 1.7)
    mujoco.mjr_render(mujoco.MjrRect(0, bar, left, height - 2 * bar), scene, context)
    draw_bar(mujoco.MjrRect(0, height - bar, left, bar), context, *top)
    draw_bar(mujoco.MjrRect(0, 0, left, bar), context, *bottom)
    return mujoco.MjrRect(left, 0, width - left, height)


class VelocityPlots:
    """Plot one or two synchronized [time, 3] series ending at the current sample."""

    def __init__(self, fps, seconds, limits):
        self.limits = np.asarray(limits)
        tick = 1 if seconds <= 5 else 2
        seconds = math.ceil(seconds / tick) * tick
        self.times = np.arange(-seconds * fps, 1, dtype=np.float32) / fps
        self.figures = []
        for limit in self.limits:
            fig = mujoco.MjvFigure()
            fig.flg_legend = fig.flg_extend = 0
            fig.range[:] = ((-seconds, 0), (-limit, limit))
            fig.gridsize[:] = (seconds // tick + 1, 5)
            fig.xformat, fig.yformat, fig.minwidth = "%.0fs", "%.2f", "-0.00"
            fig.figurergba[:] = BACKGROUND
            fig.panergba[:] = (0.085, 0.105, 0.15, 1)
            fig.gridrgb[:] = (0.22, 0.26, 0.32)
            fig.textrgb[:] = (0.70, 0.78, 0.87)
            fig.linergb[:2] = (RED, BLUE)
            fig.flg_barplot = 0
            fig.linewidth = 1
            self.figures.append(fig)

    def draw(self, rect, context, command, actual=None):
        series = ((command, RED),) if actual is None else ((command, RED), (actual, BLUE))
        count = min(len(self.times), len(command))
        header = int(context.charHeight * 1.7)
        for i, (fig, (label, unit)) in enumerate(zip(self.figures, CHANNELS)):
            x, y = rect.left, rect.bottom + rect.height * (2 - i) // 3
            top = rect.bottom + rect.height * (3 - i) // 3
            bar = mujoco.MjrRect(x, top - header, rect.width, header)
            if actual is None:
                draw_bar(bar, context, label, (f"{command[-1, i]:+.2f} {unit}", RED))
            else:
                draw_bar(bar, context, f"{label} ({unit})",
                         (f"{command[-1, i]:+.2f}", RED), (f"{actual[-1, i]:+.2f}", BLUE))
            limit = self.limits[i]
            fig.linepnt[:2] = 0
            for j, (values, _) in enumerate(series):
                times = self.times[-count:]
                samples = values[-count:, i]
                if actual is not None:
                    # Expand in coarse increments only for excursions outside the live scale.
                    limit = max(limit, math.ceil(np.abs(samples).max() * 2) / 2)
                    if j == 0:
                        times, samples = step_line(times, samples)
                n = len(samples)
                fig.linepnt[j] = n
                fig.linedata[j, :2 * n:2] = times
                fig.linedata[j, 1:2 * n:2] = samples
            fig.range[1] = (-limit, limit)
            mujoco.mjr_figure(mujoco.MjrRect(x, y, rect.width, top - header - y), fig, context)
            # Mark each current sample, including the first frame before any lines exist.
            for values, color in series:
                end = int(np.interp(values[-1, i], fig.yaxisdata, fig.yaxispixel))
                r = max(1, context.charHeight // 12)
                mujoco.mjr_rectangle(mujoco.MjrRect(fig.xaxispixel[1] - r, end - r, 2 * r, 2 * r), *color, 1)


class LiveVelocityPlots:
    """Bounded history sampled on the control clock, independently of rendering."""

    def __init__(self, fps):
        self.renderer = VelocityPlots(fps, HISTORY_SECONDS, limits=(1.5, 1.0, 2.5))
        self.history = np.empty((len(self.renderer.times), 2, 3), dtype=np.float32)
        self.reset()

    def reset(self):
        # The standing keyframe starts with zero command and zero velocity.
        self.history.fill(0)
        self.count = 1

    def update(self, command, actual):
        self.history[:-1] = self.history[1:]
        self.history[-1] = command, actual
        self.count = min(self.count + 1, len(self.history))

    def draw(self, rect, context):
        samples = self.history[-self.count:]
        self.renderer.draw(rect, context, samples[:, 0], samples[:, 1])
