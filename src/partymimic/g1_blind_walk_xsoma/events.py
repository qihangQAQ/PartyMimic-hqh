"""Motion-level start, restart, and stop diagnostics for the XSoma teacher."""

import csv
from collections import Counter
from functools import lru_cache

import mujoco
import numpy as np

from partymimic.g1_blind_walk.commands import FPS
from .sim import flat_model


@lru_cache(maxsize=1)
def _feet():
    """Local endpoints of all sole capsules for FK without a physics step."""
    model = flat_model()
    bodies, points, radii = [], [], []
    for side in ("left", "right"):
        bodies.append(model.body(f"robot/{side}_ankle_roll_link").id)
        for i in range(1, 8):
            geom = model.geom(f"robot/{side}_foot{i}_collision")
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, geom.quat)
            for sign in (-1, 1):
                points.append(geom.pos + sign * geom.size[1] * rot[2::3])
                radii.append(geom.size[0])
    return model, np.array(bodies), np.reshape(points, (2, -1, 3)), np.reshape(radii, (2, -1))


def first_foot(qpos):
    model, ids, points, radii = _feet()
    data = mujoco.MjData(model)
    previous = np.zeros(2, bool)
    for i, pose in enumerate(qpos[:FPS]):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        height = data.xpos[ids, 2, None] + np.einsum("ijk,ik->ij", points, data.xmat[ids, 6:9]) - radii
        up = height.min(1) > .005
        if i == 0 and up.any():
            return "already_airborne", None
        lifted = up & previous
        if lifted.any():
            foot = "both" if lifted.all() else ("left" if lifted[0] else "right")
            return foot, (i - 1) / FPS
        previous = up
    return "undetected", None


def averages(v, n):
    sums = np.cumsum(v, axis=0, dtype=np.float64)
    sums = np.concatenate([np.zeros_like(sums[:1]), sums])
    return (sums[n:] - sums[:-n]) / n


def still(v):
    return (np.linalg.norm(v[..., :2], axis=-1) <= .05) & (abs(v[..., 2]) <= .1)


def complete_stops(trace, segments):
    """A long zero command in a training clip must leave a settled 0.3 s window."""
    for seg in segments[1:]:
        if seg.kind == "stand" and seg.frames - seg.ramp >= 75:
            end = seg.start + seg.frames
            if not still(trace[end-15:end, 39:42].mean(0, dtype=np.float64)):
                return False
    return True


def measure(path, mode, trace, segments):
    """One row per zero -> motion -> zero cycle, even if speed changes mid-cycle."""
    if segments[0].kind != "stand" or segments[-1].kind != "stand":
        raise ValueError(f"{path}: truncated stop/go schedule")
    actual = trace[:, 39:42]
    stops = [i for i, s in enumerate(segments) if s.kind == "stand"]
    for i, j in zip(stops, stops[1:]):
        move, stop = segments[i+1], segments[j]
        a, b, c = move.start, stop.start, stop.start + stop.frames
        x, y, z = move.target
        speed = np.hypot(x, y)
        axis = np.array([x / speed, y / speed, 0.]) if speed else np.array([0., 0., np.sign(z)])
        target = speed or abs(z)
        along = actual[a:a+move.frames] @ axis
        mean = averages(along, 10)

        def crossing(ratio):
            hit = np.flatnonzero(mean >= target * ratio)
            return (int(hit[0]) + 10) / FPS if len(hit) else None

        # Require sustained response over the last second (or the entire plateau if shorter).
        response = float(along[move.ramp:][-FPS:].mean() / target)
        foot, lift = first_foot(trace[a:b, :36])
        ready = bool(still(actual[a-15:a].mean(0, dtype=np.float64))) and foot != "already_airborne"
        bad = np.flatnonzero(~still(averages(actual[b:c], 15)))
        settled = int(bad[-1]) + 1 if len(bad) else 0
        confirmed = settled + 15 <= c - b
        drift = None
        if confirmed and c-b-settled >= 25:
            drift = float(np.linalg.norm(trace[c-1, :2] - trace[c-25, :2]))
        travel = np.linalg.norm(trace[b:c, :2] - trace[b, :2], axis=1)
        yield dict(path=path, mode=mode, start=a, stop=b, end=c, direction=move.kind, vx=x, vy=y, wz=z,
                   phase_frame=a % FPS, start_ramp=move.ramp, stop_ramp=stop.ramp, ready=ready,
                   first_foot=foot, lift_s=lift, t25_s=crossing(.25), t80_s=crossing(.8),
                   response_ratio=response, success=response >= .5, settled=confirmed,
                   stop_s=settled / FPS if confirmed else None, max_excursion_m=float(travel.max()),
                   drift_m=drift, short_pause=stop.frames - stop.ramp < 75)


def matched_speed(path, trace, plan):
    """Compare the last full second at v after both direct steps and the step down from u."""
    v, u, reduced, again = (plan[i].target[0] for i in (1, 3, 4, 6))
    if not (u > v > 0 and v == reduced == again):
        raise ValueError(f"{path}: expected 0, v, 0, u, v, 0, v, 0")
    first, down, last = [float(trace[s.start-FPS:s.start, 39].mean()) for s in (plan[2], plan[5], plan[7])]
    return dict(path=path, vx=v, high_vx=u, direct=first, after_deceleration=down, restart=last)


def summarize(events):
    def quantiles(key):
        v = [e[key] for e in events if e[key] is not None]
        p = np.percentile(v, [50, 95]) if v else (None, None)
        return dict(count=len(v), median=p[0], p95=p[1])

    return dict(events=len(events), starts_from_rest=sum(e["ready"] for e in events),
                responsive=sum(e["success"] for e in events), stopped=sum(e["settled"] for e in events),
                first_foot=Counter(e["first_foot"] for e in events),
                **{k: quantiles(k) for k in ("lift_s", "t25_s", "t80_s", "stop_s", "max_excursion_m", "drift_m")})


def save_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(out, split, events, pairs):
    save_table(out / f"{split}_events.csv", events)
    if pairs:
        save_table(out / f"{split}_matched_speed.csv", pairs)
    result = summarize(events)
    result["short_pauses"] = sum(e["short_pause"] for e in events)
    result["unsettled_short"] = sum(e["short_pause"] and not e["settled"] for e in events)
    result["unsettled_long"] = sum(not e["short_pause"] and not e["settled"] for e in events)
    rows = []
    field = "phase_frame" if events[0]["mode"] == "phase_sweep" else "mode"
    for key in sorted({e[field] for e in events}):
        subset = [e for e in events if e[field] == key]
        stats = summarize(subset)
        rows.append({field: key, "events": len(subset), "responsive": stats["responsive"],
                     "stopped": stats["stopped"], "left": stats["first_foot"]["left"],
                     "right": stats["first_foot"]["right"],
                     **{f"median_{k}": stats[k]["median"] for k in
                        ("lift_s", "t25_s", "t80_s", "stop_s", "max_excursion_m", "drift_m")}})
    save_table(out / f"{split}_by_{field}.csv", rows)
    return result
