"""Stream BONES-SEED G1 into 50 Hz General motion clips, including mirrors.

    uv run python tools/data/generate_general_motion.py
    uv run python tools/data/generate_general_motion.py --limit 32
    uv run python tools/data/generate_general_motion.py --resume

Metadata checks coverage and source frame counts. No category or name filters apply.
"""

import argparse
import csv
import json
import multiprocessing
import os
import zipfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from rich.progress import track

if __package__:
    from .classify_bones import DATA, DEFAULT_META, digest, save_json
    from .prepare_bones import convert, g1_csv_header, sources
else:
    from classify_bones import DATA, DEFAULT_META, digest, save_json
    from prepare_bones import convert, g1_csv_header, sources


DEFAULT_ARCHIVE = Path.home() / "datasets/zry_20261215/zry_code/PartyMimic/data/raw/bones/g1.tar.gz"
DEFAULT_OUTPUT = DATA / "bones_general_processed"
FPS_IN, FPS = 120, 50
MIN_FRAMES = 33  # A reset for the default 32-step training horizon needs 33 frames.
GENERAL = 0
csv_header = cache(g1_csv_header)
RATES = argparse.Namespace(fps_in=FPS_IN, fps=FPS)


def read_metadata(path):
    clips, stems = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"move_g1_path", "move_duration_frames"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing G1 paths or frame counts in {path}")
        for row in reader:
            name = row["move_g1_path"] or ""
            stem = Path(name).stem
            if not name or not name.startswith("g1/csv/") or not name.endswith(".csv") or stem in stems:
                raise ValueError(f"Unexpected path or duplicate output name: {name}")
            stems.add(stem)
            clips[name] = int(row["move_duration_frames"] or "")
    if not clips:
        raise ValueError(f"No G1 clips in {path}")
    return clips


def check_existing(path, n):
    shapes = {"joint_pos": (n, 29), "body_pos_w": (n, 1, 3), "body_quat_w": (n, 1, 4)}
    try:
        with np.load(path, allow_pickle=False) as d:
            if set(d.files) != shapes.keys() | {"control_mode", "fps"}:
                return False
            for key, shape in shapes.items():
                array = d[key]
                if array.shape != shape or not np.isfinite(array).all():
                    return False
            return d["control_mode"].item() == GENERAL and d["fps"].item() == FPS
    except (ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def write_clip(output, relative, frames, n, payload):
    target = output / relative
    if payload is None:
        if not check_existing(target, n):
            raise ValueError(f"Invalid existing General clip: {target}")
    else:
        try:
            data = convert(payload, csv_header(), frames, GENERAL, RATES)
        except (ValueError, IndexError, OverflowError) as exc:
            return "invalid", "", 0, str(exc)
        if len(data["joint_pos"]) != n:
            raise ValueError(f"Unexpected resampling length for {relative}")
        tmp = target.with_suffix(".npz.tmp")
        with tmp.open("wb") as f:
            np.savez(f, **data)
        tmp.replace(target)
    return relative.parent.name, str(relative), n, ""


def convert_archive(archive, output, clips, limit, workers, resume):
    """Read gzip sequentially and bound the number of CSV payloads queued for workers."""
    seen, pending = set(), deque()
    existing = set()
    if resume:
        for folder in ("motions", "short"):
            existing.update(str(p.relative_to(output)) for p in (output / folder).glob("*.npz"))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for name, read in sources(archive):
            if name not in clips or name in seen:
                yield name, ("duplicate" if name in seen else "no_metadata", "", 0, "")
                continue
            seen.add(name)
            frames = clips[name]
            n = 1 + (frames - 1) * FPS // FPS_IN
            folder = "short" if n < MIN_FRAMES else "motions"
            relative = Path(folder) / (Path(name).stem + ".npz")
            payload = None if str(relative) in existing else read()
            existing.discard(str(relative))
            future = pool.submit(write_clip, output, relative, frames, n, payload)
            pending.append((name, future))
            if len(pending) >= 2 * workers:
                first, result = pending.popleft()
                yield first, result.result()
            if limit and len(seen) == limit:
                break
        for name, result in pending:
            yield name, result.result()
    if not limit or len(seen) < limit:
        for name in sorted(clips.keys() - seen):
            yield name, ("missing", "", 0, "")
    for extra in sorted(existing):
        yield extra, ("unexpected_npz", "", 0, "")


def generate(args):
    archive, output = args.src.resolve(), args.output.resolve()
    config_path = output / "metadata/collection_config.json"
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        if not args.resume or not config_path.is_file():
            raise ValueError(f"Refusing to overwrite {output}. Use a new --output or resume a matching run.")
    clips = read_metadata(args.metadata)
    config = dict(source=str(archive), archive_size=archive.stat().st_size,
                  archive_mtime_ns=archive.stat().st_mtime_ns, metadata=str(args.metadata.resolve()),
                  metadata_sha256=digest(args.metadata), metadata_clips=len(clips), limit=args.limit,
                  fps_in=FPS_IN, fps=FPS, control_mode=GENERAL, min_frames=MIN_FRAMES)
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Source or settings changed. Choose a different --output.")
    for folder in ("motions", "short", "metadata", "analysis"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    save_json(config_path, config)
    manifest = output / "metadata/manifest.csv"
    issues = output / "analysis/issues.csv"
    counts, frames = Counter(), Counter()
    total = min(args.limit or len(clips), len(clips))
    print(f"{archive}\n{total:,} clips, {FPS_IN} -> {FPS} Hz, General only -> {output}", flush=True)
    pending_manifest = manifest.with_suffix(".csv.tmp")
    pending_issues = issues.with_suffix(".csv.tmp")
    with (
        pending_manifest.open("w", newline="", encoding="utf-8") as mf,
        pending_issues.open("w", newline="", encoding="utf-8") as ef,
    ):
        written, errors = csv.writer(mf), csv.writer(ef)
        written.writerow(["move_g1_path", "source_frames", "file", "frames", "control_mode", "status"])
        errors.writerow(["move_g1_path", "status", "detail"])
        results = convert_archive(archive, output, clips, args.limit, args.workers, args.resume)
        for name, (status, path, n, detail) in track(results, total=total, description="General motions"):
            counts[status] += 1
            if path:
                frames[status] += n
                written.writerow([name, clips[name], path, n, GENERAL, status])
            else:
                errors.writerow([name, status, detail])
    pending_manifest.replace(manifest)
    pending_issues.replace(issues)
    failed = sum(counts.values()) - counts["motions"] - counts["short"]
    hours = frames["motions"] / FPS / 3600
    save_json(output / "analysis/summary.json", dict(clips=counts, frames=frames, training_hours=hours,
                                                     input_issues=failed, control_mode=GENERAL))
    print(f"{counts['motions']:,} training clips ({hours:.2f} h), {counts['short']:,} short, {failed} issues.")
    if failed:
        raise SystemExit(f"Input issues detected. See {issues}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=DEFAULT_ARCHIVE, help="BONES-SEED g1.tar.gz")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_META, help="Official seed_metadata_v004.csv")
    parser.add_argument("--output", type=Path, help="Default data/bones_general_processed, or bones_general_preview with --limit")
    parser.add_argument("--limit", type=int, help="Only convert the first N clips in archive order")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--resume", action="store_true", help="Validate and reuse clips from a matching run")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    if not args.src.is_file() or not args.metadata.is_file():
        parser.error(f"Expected archive {args.src} and metadata {args.metadata}")
    if args.output is None:
        args.output = DATA / "bones_general_preview" if args.limit else DEFAULT_OUTPUT
    try:
        generate(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
