"""Stream BONES-SEED G1 into the 50 Hz sparse5_velocity training directory.

  python tools/data/classify_bones.py --out data/bones_demo
  python tools/data/prepare_bones.py --src /path/to/g1.tar.gz --out data/bones_demo --limit 20
  python tools/data/analyze_bones.py --out data/bones_demo

Omit --limit for the full dataset. Repeat with --resume to skip completed files. Gzip still
has to be read sequentially. The archive and extracted CSVs are always opened read-only.
"""

import argparse
import csv
import gzip
import io
import json
import math
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from rich.progress import track
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

if __package__:
    from .classify_bones import DEFAULT_OUT, MODES, digest, save_json
else:
    from classify_bones import DEFAULT_OUT, MODES, digest, save_json


def find_source(path):
    path = path.resolve()
    if path.is_file():
        return path
    if (path / "g1.tar.gz").is_file():
        return path / "g1.tar.gz"
    for root in (path / "g1/csv", path):
        if root.is_dir() and root.parts[-2:] == ("g1", "csv"):
            return root
    matches = list(path.rglob("g1.tar.gz"))
    if len(matches) != 1:
        raise SystemExit("Pass a single g1.tar.gz or an extracted g1/csv directory with --src")
    return matches[0]


def sources(root):
    """Readers are valid until the next yield. Skip unselected archive members without copying their data."""
    if root.is_dir():
        for path in root.rglob("*.csv"):
            yield "g1/csv/" + path.relative_to(root).as_posix(), path.read_bytes
        return
    with gzip.open(root, "rb") as stream, tarfile.open(fileobj=stream, mode="r|", bufsize=256 * 1024) as archive:
        for member in archive:
            if member.isfile() and member.name.endswith(".csv"):
                yield member.name.removeprefix("./"), lambda m=member: archive.extractfile(m).read()
            archive.members.clear()  # no lookups or link extraction in streaming mode


def heading_velocity(qpos, fps):
    """From wxyz pelvis pose to forward/left speed (m/s) and yaw derivative (rad/s)."""
    rotation = Rotation.from_quat(qpos[:, [4, 5, 6, 3]]).as_matrix()
    x, y = rotation[:, 0, 0], rotation[:, 1, 0]
    if np.min(x * x + y * y) < 1e-6:
        raise ValueError("vertical pelvis x axis, undefined heading")
    yaw = np.unwrap(np.arctan2(y, x))
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = np.gradient(qpos[:, :2], 1 / fps, axis=0).T
    return np.column_stack((c * dx + s * dy, -s * dx + c * dy, np.gradient(yaw, 1 / fps)))


def smooth(raw, args):
    # Symmetric, per-clip filters. Only the command is changed, never the reference pose.
    if args.smooth == "gaussian":
        return gaussian_filter1d(raw, args.sigma_sec * args.fps, axis=0, mode="reflect", truncate=3)
    if args.smooth == "savgol":
        window = min(round(args.window_sec * args.fps) | 1, (len(raw) - 1) | 1)
        if window > args.polyorder:
            return savgol_filter(raw, window, args.polyorder, axis=0, mode="interp")
    return raw


def convert(payload, header, frames, mode, args):
    if __package__:
        from .prep_motions import lean, load_bones_csv, resample
    else:
        from prep_motions import lean, load_bones_csv, resample

    buf = io.BytesIO(payload)
    if buf.readline().decode("utf-8-sig").strip().split(",") != header:
        raise ValueError("unexpected G1 CSV header or joint order")
    ids = np.fromiter((int(line.partition(b",")[0]) for line in buf if line.strip()), dtype=np.int64)
    if len(ids) != frames or len(ids) < 2 or not np.all(np.diff(ids) == 1):
        raise ValueError(f"frame sequence mismatch, expected {frames}, read {len(ids)}")
    buf.seek(0)
    source = load_bones_csv(buf)
    if len(source) != frames or not np.isfinite(source).all():
        raise ValueError("invalid source trajectory or NaN/Inf")
    qpos = resample(source, args.fps_in, args.fps)
    if len(qpos) < 2:
        raise ValueError("too short to differentiate")
    data = lean(qpos, args.fps)
    data["control_mode"] = np.array(mode, dtype=np.int8)
    if mode == 1:
        raw = heading_velocity(qpos, args.fps)
        data["velocity_command_raw"] = raw.astype(np.float32)
        data["velocity_command"] = smooth(raw, args).astype(np.float32)
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("non-finite output")
    return data


def targets(counts, limit):
    if not limit or sum(counts) <= limit:
        return counts
    # Sample both modes even if the beginning of the archive contains mostly general clips.
    v = min(counts[1], max(1, round(0.3 * limit)))
    g = min(counts[0], limit - v)
    return [g, min(counts[1], limit - g)]


def g1_csv_header():
    from partymimic.g1.g1_constants import G1_JOINT_NAMES

    return ["Frame", "root_translateX", "root_translateY", "root_translateZ",
            "root_rotateX", "root_rotateY", "root_rotateZ"] + [j + "_dof" for j in G1_JOINT_NAMES]


def prepare(args, manifest, clips, goal):
    header = g1_csv_header()
    root = find_source(args.src)
    motions = args.out / "motions"
    state = args.out / "metadata/preparation.json"
    cfg = {k: getattr(args, k) for k in ("fps_in", "fps", "smooth", "sigma_sec", "window_sec", "polyorder", "limit")}
    cfg.update(source=str(root), catalog_sha256=digest(manifest), target_clips=goal)
    if root.is_file():
        cfg.update(archive_size=root.stat().st_size, archive_mtime_ns=root.stat().st_mtime_ns)
    if state.exists():
        if not args.resume or json.loads(state.read_text()) != cfg:
            raise SystemExit("Use --resume with the original settings, or use a different --out for a new run.")
    elif any(motions.glob("*.npz")):
        raise SystemExit(f"Unmanaged NPZs in {motions}. Choose a new --out.")
    motions.mkdir(parents=True, exist_ok=True)
    save_json(state, cfg)
    report = args.out / "analysis/statistics/preparation.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    seen, selected, counts = set(), [0, 0], Counter()
    pending = report.with_suffix(".csv.tmp")
    with pending.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["move_g1_path", "control_mode", "file", "frames", "status", "detail"])

        def record(path, mode, file, n, status, detail=""):
            counts[status] += 1
            writer.writerow([path, mode, file, n, status, detail])

        def jobs():
            for path, read in sources(root):
                if path not in clips:
                    record(path, "", "", "", "no_metadata")
                    continue
                mode, expected = clips[path]
                if path in seen:
                    record(path, mode, "", "", "duplicate")
                    continue
                seen.add(path)
                if selected[mode] < goal[mode]:
                    selected[mode] += 1
                    yield path, read, mode, expected
                if args.limit and selected == goal:
                    break

        for path, read, mode, expected in track(jobs(), total=sum(goal), description="G1 clips"):
            name = Path(path).stem + ".npz"
            target = motions / name
            short_path = args.out / "short" / name
            try:
                if args.resume and (target.is_file() or short_path.is_file()):
                    if not target.is_file():
                        target = short_path
                    with np.load(target) as d:
                        n = len(d["joint_pos"])
                    status = "short" if target == short_path else "resumed"
                    record(path, mode, str(target.relative_to(args.out)), n, status)
                    continue
                data = convert(read(), header, expected, mode, args)
            except (ValueError, IndexError, OverflowError) as exc:
                record(path, mode, "", "", "invalid", str(exc))
                continue
            n = len(data["joint_pos"])
            # The default horizon of 32 needs 33 frames for a reset. Keep shorter labelled clips separately.
            status = "written"
            if n < 33:
                target = short_path
                target.parent.mkdir(exist_ok=True)
                status = "short"
            tmp = target.with_suffix(".npz.tmp")
            with tmp.open("wb") as out:
                np.savez(out, **data)
            tmp.replace(target)
            record(path, mode, str(target.relative_to(args.out)), n, status)
        if not args.limit or selected != goal:
            for path in clips.keys() - seen:
                record(path, clips[path][0], "", "", "missing")
    pending.replace(report)
    print(f"{dict(counts)} -> {motions}\nReport: {report}")
    if any(counts[k] for k in ("invalid", "missing", "duplicate", "no_metadata")):
        raise SystemExit("Input issues detected. See preparation.csv for affected clips.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, help="archive, dataset root containing one g1.tar.gz, or extracted g1/csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fps-in", type=float, help="defaults to the catalog source rate (120 Hz)")
    parser.add_argument("--fps", type=int, choices=[50], default=50, help="sparse5_velocity requires 50 Hz")
    parser.add_argument("--smooth", choices=["none", "gaussian", "savgol"], default="gaussian")
    parser.add_argument("--sigma-sec", type=float, default=0.4, help="Gaussian standard deviation in seconds (0.4)")
    parser.add_argument("--window-sec", type=float, default=0.62, help="Savitzky-Golay window in seconds")
    parser.add_argument("--polyorder", type=int, default=2)
    parser.add_argument("--limit", type=int, help="small test with roughly 70/30 general/velocity clips")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="summarize the classified selection without conversion")
    args = parser.parse_args()
    manifest = args.out / "metadata/classification.csv"
    if not manifest.is_file():
        parser.error(f"Run classify_bones.py --out {args.out} first")
    if args.fps_in is None:
        stats = args.out / "analysis/statistics/classification.json"
        args.fps_in = json.loads(stats.read_text())["source_fps"]
    if not all(math.isfinite(v) and v > 0 for v in (args.fps_in, args.sigma_sec, args.window_sec)):
        parser.error("Frame rate and smoothing times must be positive")
    if args.polyorder < 0 or args.polyorder >= (round(args.window_sec * args.fps) | 1):
        parser.error("Expected 0 <= polyorder < window length")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    with manifest.open(encoding="utf-8", newline="") as f:
        clips = {r["move_g1_path"]: (int(r["control_mode"]), int(r["source_frames"])) for r in csv.DictReader(f)}
    v = sum(mode for mode, _ in clips.values())
    goal = targets([len(clips) - v, v], args.limit)
    print(f"{len(clips):,} classified. Selected: {dict(zip(MODES, goal))}. {args.fps_in:g} -> {args.fps} Hz.")
    if args.dry_run:
        return
    if args.src is None:
        parser.error("--src is required for conversion")
    prepare(args, manifest, clips, goal)


if __name__ == "__main__":
    main()
