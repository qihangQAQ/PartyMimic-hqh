"""Seeded, continuous velocity schedules. File boundaries never trigger command changes."""

from dataclasses import dataclass, replace

import numpy as np

from partymimic.motion import CONTROL_DT

FPS = round(1 / CONTROL_DT)
WEIGHTS = dict(stand=10, forward=20, backward=10, lateral=10, turn=10, forward_turn=15,
               diagonal=10, omni=10, slow=5)
# Cumulative probability, min/max seconds. The top 20% of durations are holds.
DURATIONS = ((.15, .5, 1.5), (.65, 1.5, 4), (.90, 4, 8), (1., 8, 15))
MOVING = tuple(WEIGHTS)[1:]
MOVING_CDF = np.cumsum([WEIGHTS[k] for k in MOVING])
MOVING_CDF = MOVING_CDF / MOVING_CDF[-1]


@dataclass(frozen=True)
class Segment:
    start: int  # relative to this clip, negative when continuing from the previous clip
    frames: int
    ramp: int
    kind: str
    style: str
    target: tuple

    def interval(self, n):
        return max(0, self.start), min(n, self.start + self.frames)


class CommandStream:
    def __init__(self, seed, split, world, episode=0):
        self.rng = np.random.default_rng([seed, split, world, episode])
        # Every tenth world alternates movement with full stops. Compensate for
        # its 50% standing share in the remaining worlds to target 10% overall.
        self.stop_go = world % 10 == 9
        self.previous = np.zeros(3, dtype=np.float32)
        self.tail = None
        self.current = None

    def _target(self):
        r = self.rng
        if (self.stop_go and self.previous.any()) or (not self.stop_go and r.random() < 1/18):
            return "stand", (0., 0., 0.)
        kind = MOVING[MOVING_CDF.searchsorted(r.random())]
        # Include the keyboard endpoints along with continuous speeds.
        def speed(lo, hi, key):
            return key if r.random() < .1 else r.uniform(lo, hi)

        def signed(value):
            return value if r.random() < .5 else -value

        if kind == "forward":
            return kind, (speed(.1, 1., 1.), 0., 0.)
        if kind == "backward":
            return kind, (-speed(.1, .6, .6), 0., 0.)
        if kind == "lateral":
            return kind, (0., signed(speed(.1, .5, .5)), 0.)
        if kind == "turn":
            return kind, (0., 0., signed(speed(.2, 2., 1.)))
        if kind == "forward_turn":
            return kind, (speed(.1, 1., 1.), 0., signed(speed(.2, 1.5, 1.)))
        if kind == "slow":
            return kind, tuple(r.uniform(-1, 1, 3) * [.2, .2, .3])
        # Reduce simultaneous extremes when walking diagonally and turning.
        x = r.uniform(.1, .9) if r.random() < .65 else -r.uniform(.1, .5)
        y = signed(r.uniform(.1, .45))
        return kind, (x, y, 0. if kind == "diagonal" else signed(r.uniform(.2, 1.2)))

    def _sample(self, start):
        r = self.rng
        kind, target = self._target()
        u = r.random()
        prev = 0.
        for prob, lo, hi in DURATIONS:
            if u < prob:
                frames = round(FPS * (lo + (hi - lo) * (u - prev) / (prob - prev)))
                break
            prev = prob
        style = "hold" if u >= .8 else ("smooth" if r.random() < .375 else "step")
        values = np.broadcast_to(np.asarray(target, np.float32), (frames, 3)).copy()
        # Ease the most abrupt reversals even when a direct change was drawn.
        delta = np.abs(values[0] - self.previous)
        if (delta > [1.3, .9, 2.6]).any():
            style = "smooth"
        ramp = 0
        if style == "smooth":
            ramp = int(r.integers(15, min(75, frames - 1) + 1))
            t = np.arange(1, ramp + 1, dtype=np.float32)[:, None] / ramp
            alpha = t * t * (3 - 2 * t)
            values[:ramp] = (1 - alpha) * self.previous + alpha * values[0]
        self.previous = values[-1].copy()
        self.current = Segment(start, frames, ramp, kind, style, target)
        self.tail = values

    def take(self, frames):
        commands = np.empty((frames, 3), np.float32)
        segments = []
        cursor = 0
        while cursor < frames:
            if self.tail is None or not len(self.tail):
                self._sample(cursor)
            segments.append(self.current)
            count = min(len(self.tail), frames - cursor)
            commands[cursor:cursor + count] = self.tail[:count]
            self.tail = self.tail[count:]
            cursor += count
        self.current = replace(self.current, start=self.current.start - frames)
        return commands, segments


class XSomaBasicStream(CommandStream):
    """Independent basic movements. Stops occur naturally, without forced start/stop cycles."""

    weights = dict(stand=10, forward=20, backward=10, lateral=10, turn=10, forward_turn=10,
                   diagonal=10, omni=5, slow=15)
    limits = [[-1., 1.], [-.9, .9], [-1., 1.]]
    _cdf = np.cumsum(list(weights.values()))

    def _target(self):
        r = self.rng
        kind = tuple(self.weights)[self._cdf.searchsorted(r.uniform(0, 100), side="right")]

        def signed(lo, hi):
            return (1 if r.random() < .5 else -1) * r.uniform(lo, hi)

        if kind == "stand":
            target = (0., 0., 0.)
        elif kind == "forward":
            target = (r.uniform(.1, 1.), 0., 0.)
        elif kind == "backward":
            target = (-r.uniform(.1, 1.), 0., 0.)
        elif kind == "lateral":
            target = (0., signed(.1, .9), 0.)
        elif kind == "turn":
            target = (0., 0., signed(.1, 1.))
        elif kind == "forward_turn":
            target = (r.uniform(.1, 1.), 0., signed(.1, 1.))
        elif kind == "slow":
            # Equal draws of forward, backward, sidestep and in-place turn.
            direction = r.integers(4)
            speed = r.uniform(.05, .3)
            if direction < 2:
                target = (speed if direction == 0 else -speed, 0., 0.)
            else:
                value = speed if r.random() < .5 else -speed
                target = (0., value, 0.) if direction == 2 else (0., 0., value)
        else:
            # Limit combined translation to 1 m/s.
            target = (signed(.1, .8), signed(.1, .6), signed(.1, 1.) if kind == "omni" else 0.)
        return kind, target
