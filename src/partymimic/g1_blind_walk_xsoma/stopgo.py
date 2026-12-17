"""Complete, independently warmed XSoma start/stop schedules, in 50 Hz frames."""

import numpy as np

from partymimic.g1_blind_walk.commands import FPS, Segment

FRAMES = 20 * FPS
ZERO = (0., 0., 0.)
SWEEP_TARGETS = [(x, 0., 0.) for x in (.1, .2, .3, .5, .8, -.3)] + [
    (0., .3, 0.), (0., -.3, 0.), (0., 0., .5)]
WEIGHTS = dict(standard=40, low_repeat=25, matched_speed=15, rapid=10, redirect=10)
LEFT_PHASE = (30, 35)
RIGHT_PHASE = (10, 15)


def direction(target):
    x, y, z = target
    if sum(bool(v) for v in target) > 1:
        return "combined"
    if x:
        return "forward" if x > 0 else "backward"
    if y:
        return "left" if y > 0 else "right"
    if z:
        return "yaw_left" if z > 0 else "yaw_right"
    return "stand"


def render(changes):
    """Convert (start frame, target, ramp frames) to a complete clip and segment table."""
    commands = np.zeros((FRAMES, 3), np.float32)
    segments = []
    previous = ZERO
    for (start, target, ramp), (end, _, _) in zip(changes, changes[1:] + [(FRAMES, ZERO, 0)]):
        if not 0 <= ramp < end - start:
            raise ValueError("Invalid stop/go segment")
        commands[start:end] = target
        if ramp:
            t = np.arange(1, ramp + 1)[:, None] / ramp
            commands[start:start + ramp] = previous + (np.subtract(target, previous) * t**2 * (3 - 2*t))
        style = "smooth" if ramp else ("step" if start else "hold")
        segments.append(Segment(start, end - start, ramp, direction(target), style, target))
        previous = target
    return commands, segments


def phase_sweep(index):
    """Cross nine targets with ten onset phases. Vary stop timing within each triplet."""
    target, phase = divmod(index, 10)
    first = 75 + (phase * 5 - 75) % FPS
    changes = [(0, ZERO, 0)]
    for i, duration in enumerate((150, 163, 180)):
        start = first + 6 * FPS * i
        changes.extend([(start, SWEEP_TARGETS[target], 0), (start + duration, ZERO, 0)])
    return render(changes)


def modes(seed, split, count):
    """Largest remainders preserve the requested mix, even for small test sets."""
    rng = np.random.default_rng([seed, split, 902])
    shares = np.array(list(WEIGHTS.values())) * count / 100
    quotas = shares.astype(int)
    quotas[np.argsort(quotas - shares, kind="stable")[:count - quotas.sum()]] += 1
    names = np.repeat(list(WEIGHTS), quotas)
    rng.shuffle(names)
    return names.tolist()


def _target(rng, low=False, exclude=None):
    # Matched-speed clips add extra forward starts. Split the other axes evenly by sign.
    kinds = ("forward", "backward", "left", "right", "yaw_left", "yaw_right", "combined")
    weights = np.array([42, 16, 8, 8, 5, 5, 16])
    if exclude:
        weights[kinds.index(exclude)] = 0
    if low:
        weights[-1] = 0
    kind = rng.choice(kinds, p=weights / weights.sum())
    if low:
        speed = float(rng.choice([.1, .15, .2, .3, .4, .5], p=[.1, .1, .16, .16, .12, .36]))
    else:
        edges = [.1, .2, .4, .6, .8, 1.]
        p = np.array([25, 25, 20, 15, 15])
        if kind in ("backward", "left", "right"):
            p[-1] = 0
        k = rng.choice(5, p=p / p.sum())
        speed = rng.uniform(edges[k], edges[k+1])
    if kind == "combined":
        sign = 1 if rng.random() < .5 else -1
        if rng.random() < .5:
            return (.8 * speed, sign * .6 * speed, 0.)
        return (speed, 0., sign * rng.uniform(.1, 1.))
    axis = kinds.index(kind) // 2
    target = [0., 0., 0.]
    target[axis] = speed if kinds.index(kind) % 2 == 0 else -speed
    return tuple(target)


def _cycles(mode, rng):
    """A cycle can contain multiple consecutive nonzero commands before its stop."""
    if mode == "matched_speed":
        v = float(rng.choice([.2, .3, .5], p=[.25, .25, .5]))
        u = float(rng.choice([.6, .8, 1.], p=[.2, .6, .2]))
        target = (v, 0., 0.)
        return [[target], [(u, 0., 0.), target], [target]]
    if mode == "rapid":
        return [[_target(rng)] for _ in range(5)]
    count = int(rng.integers(3, 5))
    if mode == "low_repeat":
        return [[_target(rng, low=True)]] * count
    if mode not in ("standard", "redirect"):
        raise ValueError(f"Unknown stop/go mode {mode}")
    cycles = []
    for _ in range(count):
        previous = direction(cycles[-1][0]) if mode == "redirect" and cycles else None
        cycles.append([_target(rng, exclude=previous)])
    return cycles


def phase_window(target):
    x, y, z = target
    return RIGHT_PHASE if (y or z or x) < 0 else LEFT_PHASE


def _starts(rng, cycles, timed, spans):
    """Find feasible onsets backwards, then sample forwards without truncating any stop."""
    frames = np.arange(FRAMES + 1)
    possible = frames == FRAMES
    candidates = []
    for interval, cycle, align in reversed(list(zip(spans, cycles, timed))):
        lo, hi = interval
        count = np.r_[0, possible.cumsum()]
        possible = count[(frames + hi + 1).clip(max=FRAMES+1)] > count[(frames + lo).clip(max=FRAMES+1)]
        if align:
            a, b = phase_window(cycle[0])
            possible &= (a <= frames % FPS) & (frames % FPS <= b)
        candidates.append(frames[possible])
    starts = []
    lo, hi = 75, 150
    for valid, (minimum, maximum) in zip(reversed(candidates), spans):
        choices = valid[(lo <= valid) & (valid <= hi)]
        if not len(choices):
            return None
        start = int(rng.choice(choices))
        starts.append(start)
        lo, hi = start + minimum, start + maximum
    return starts + [FRAMES]


def plan(seed, split, index, attempt, mode):
    """Train step starts follow the pilot. Test, rapid and ramp starts use the free-running clock."""
    rng = np.random.default_rng([seed, split, index, attempt, 714])
    cycles = _cycles(mode, rng)
    rapid = mode == "rapid"
    # Rapid restarts are all steps and matched trials keep the two direct starts identical in style.
    def ramp():
        return int(rng.integers(10, 41)) if not rapid and rng.random() < .25 else 0

    for _ in range(50):
        on = [0 if mode == "matched_speed" else ramp() for _ in cycles]
        off = [ramp() for _ in cycles]
        timed = [not split and not rapid and not r for r in on]
        rests = [(15, 60) if rapid and i < len(cycles)-1 else (75, 150) for i in range(len(cycles))]
        movement = [(50, 150) if rapid else (100 * len(c), 200 * len(c)) for c in cycles]
        spans = [(a+c+r, b+d+r) for (a, b), (c, d), r in zip(rests, movement, off)]
        starts = _starts(rng, cycles, timed, spans)
        if starts is not None:
            break
    else:
        raise ValueError("No feasible 20 s stop/go schedule")
    changes = [(0, ZERO, 0)]
    for i, cycle in enumerate(cycles):
        a = starts[i]
        end = starts[i+1] - off[i]
        lo, hi = movement[i]
        b = int(rng.integers(max(a+lo, end-rests[i][1]), min(a+hi, end-rests[i][0]) + 1))
        changes.append((a, cycle[0], on[i]))
        if len(cycle) == 2:
            mid = int(rng.integers(max(a+100, b-200), min(a+200, b-100)+1))
            changes.append((mid, cycle[1], 0))
        changes.append((b, ZERO, off[i]))
    return render(changes)
