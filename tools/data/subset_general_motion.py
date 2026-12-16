"""Build a duration-limited, mirror-balanced BONES-SEED General library from complete clips.

    uv run python tools/data/subset_general_motion.py --hours 200 --seed 42 --output data/bones_general_200h
"""

import argparse
import csv
import json
import math
import os
import random
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from rich.progress import track

if __package__:
    from .classify_bones import DATA, DEFAULT_META, digest, save_json
    from .generate_general_motion import DEFAULT_OUTPUT as SOURCE, FPS, MIN_FRAMES, check_existing
else:
    from classify_bones import DATA, DEFAULT_META, digest, save_json
    from generate_general_motion import DEFAULT_OUTPUT as SOURCE, FPS, MIN_FRAMES, check_existing


FRAMES_PER_HOUR = FPS * 3600


@dataclass(frozen=True, slots=True)
class Clip:
    path: str
    file: str
    frames: int
    source_frames: int
    mirror: bool
    package: str
    category: str
    movement: str
    content: str

    @property
    def group(self):
        # The capture path includes take and actor. A content label can span many captures.
        return self.path[:-6] + ".csv" if self.mirror else self.path

    @property
    def stratum(self):
        return self.package, self.category, self.movement


def read_clips(manifest, metadata):
    rows, files = {}, set()
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] != "motions":
                continue
            path, file = row["move_g1_path"], row["file"]
            n = int(row["frames"])
            if (path in rows or file in files or not path.endswith(".csv")
                    or file != f"motions/{Path(path).stem}.npz"
                    or n < MIN_FRAMES or row["control_mode"] != "0"):
                raise ValueError(f"Invalid or duplicate General manifest entry: {path} -> {file}")
            rows[path] = file, n, int(row["source_frames"])
            files.add(file)
    if not rows:
        raise ValueError(f"No training clips in {manifest}")
    clips = {}
    with metadata.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            path = row["move_g1_path"]
            if path not in rows:
                continue
            file, n, source_frames = rows[path]
            mirror = row["is_mirror"].lower()
            if (path in clips or source_frames != int(row["move_duration_frames"])
                    or mirror not in ("true", "false") or (mirror == "true") != path.endswith("_M.csv")):
                raise ValueError(f"Inconsistent metadata for {path}")
            clips[path] = Clip(path, file, n, source_frames, mirror == "true", row["package"], row["category"],
                               row["content_type_of_movement"], row["content_name"].removesuffix("_M"))
    if len(clips) != len(rows):
        raise ValueError(f"Missing metadata for {next(iter(rows.keys() - clips.keys()))}")
    return [clips[k] for k in sorted(clips)]


def durations(clips, key):
    totals = Counter()
    for clip in clips:
        totals[key(clip)] += clip.frames
    return totals


def select(clips, budget, seed):
    """Allocate whole clips by frame count. Cover every capture before adding second directions."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for clip in clips:
        groups[clip.group].append(clip)
    primary, extra, interchangeable = [], [], {}
    for group in groups.values():
        # Start with the shorter direction when resampling differs by a frame.
        group.sort(key=lambda c: c.frames)
        a = group[0]
        primary.append(a)
        if len(group) == 2:
            b = group[1]
            if a.stratum != b.stratum or a.mirror == b.mirror:
                raise ValueError(f"Inconsistent mirror pair for {a.group}")
            extra.append(b)
            if a.frames == b.frames:
                interchangeable[a.group] = b

    totals = durations(clips, lambda c: c.stratum)
    total = sum(totals.values())
    if not 0 < budget <= total:
        raise ValueError(f"Target must be positive and within the source duration ({total / FRAMES_PER_HOUR:.6f} h)")
    if sum(c.frames for c in primary) <= budget:
        chosen, candidates = primary.copy(), extra
    else:  # Small subsets cannot keep every capture. Never spend that budget on duplicates.
        chosen, candidates = [], primary.copy()

    # Prefer less frequently recorded content within each stratum. Shuffle ties reproducibly.
    freq = Counter(c.content for c in primary)
    rng.shuffle(candidates)
    candidates.sort(key=lambda c: freq[c.content])
    used = durations(chosen, lambda c: c.stratum)
    base = sum(used.values())
    # Allocate the remaining budget proportionally after protecting the unpaired takes.
    quota = {k: used[k] + (n - used[k]) * (budget - base) // max(total - base, 1) for k, n in totals.items()}
    remaining = []
    for c in candidates:
        if used[c.stratum] + c.frames <= quota[c.stratum]:
            chosen.append(c)
            used[c.stratum] += c.frames
        else:
            remaining.append(c)

    # Distribute the small rounding remainder across strata before using any stratum twice.
    left = budget - sum(used.values())
    rank = Counter()

    def priority(c):
        rank[c.stratum] += 1
        return rank[c.stratum], used[c.stratum] - quota[c.stratum]

    remaining.sort(key=priority)
    last_by_length = {c.frames: i for i, c in enumerate(remaining)}
    for i, c in enumerate(remaining):
        # Close the budget exactly whenever a single unused clip fits the remainder.
        if last_by_length.get(left, -1) >= i:
            chosen.append(remaining[last_by_length[left]])
            left = 0
            break
        if c.frames <= left:
            chosen.append(c)
            left -= c.frames
    if not chosen or left > FPS * 60:
        raise ValueError(f"Cannot meet the target with whole clips ({left} frames short)")

    # Only swap equal-duration single directions. This preserves all quotas and the frame cap.
    counts = Counter(c.group for c in chosen)
    fixed, flexible = [], []
    for c in chosen:
        if counts[c.group] == 1 and c.group in interchangeable:
            flexible.append(c)
        else:
            fixed.append(c)
    balance = Counter()
    for c in fixed:
        balance[c.stratum] += -c.frames if c.mirror else c.frames
    rng.shuffle(flexible)
    for c in sorted(flexible, key=lambda c: -c.frames):
        delta = balance[c.stratum]
        mirror = delta > 0 if delta else rng.choice([False, True])
        pick = c if c.mirror == mirror else interchangeable[c.group]
        fixed.append(pick)
        balance[c.stratum] += -pick.frames if pick.mirror else pick.frames
    return sorted(fixed, key=lambda c: c.file)


def stats(clips):
    frames = sum(c.frames for c in clips)
    mirrored = sum(c.frames for c in clips if c.mirror)
    groups = Counter(c.group for c in clips)
    return dict(clips=len(clips), frames=frames, hours=frames / FRAMES_PER_HOUR,
                groups=len(groups), paired_groups=len(clips) - len(groups),
                original_frames=frames - mirrored, mirror_frames=mirrored, mirror_percent=100 * mirrored / frames,
                packages=len({c.package for c in clips}), categories=len({c.category for c in clips}),
                movements=len({c.movement for c in clips}), contents=len({c.content for c in clips}))


def distribution(source, selected):
    for level in ("package", "category", "movement"):
        before, after = [durations(pool, lambda c: getattr(c, level)) for pool in (source, selected)]
        total, kept = before.total(), after.total()
        for name, n in before.most_common():
            x, y = 100 * n / total, 100 * after[name] / kept
            yield (level, name, n / FRAMES_PER_HOUR, after[name] / FRAMES_PER_HOUR, x, y, y - x)


def plot(path, rows):
    from matplotlib.figure import Figure

    packages = [r for r in rows if r[0] == "package"]
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    for offset, col, label, color in [(-.18, 4, "Full library", "#9aaabe"), (.18, 5, "Subset", "#087e76")]:
        ax.barh([i + offset for i in range(len(packages))], [r[col] for r in packages],
                height=.33, color=color, label=label)
    ax.set_yticks(range(len(packages)), [r[1] for r in packages])
    ax.invert_yaxis()
    ax.set_xlabel("Share of training time (%)")
    ax.set_title("BONES-SEED G1   /   General motion by package", loc="left")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150)


def write_reports(root, selected, config, summary, rows):
    meta, analysis = root / "metadata", root / "analysis"
    meta.mkdir()
    analysis.mkdir()
    save_json(meta / "selection_config.json", config)
    save_json(analysis / "summary.json", summary)
    with (meta / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["move_g1_path", "source_frames", "file", "frames", "control_mode", "status",
                         "is_mirror", "group", "package", "category", "content_type_of_movement", "content"])
        for c in selected:
            writer.writerow([c.path, c.source_frames, c.file, c.frames, 0, "motions",
                             c.mirror, c.group, c.package, c.category, c.movement, c.content])
    with (analysis / "category_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["level", "name", "source_hours", "selected_hours", "source_pct", "selected_pct", "delta_pp"])
        writer.writerows(rows)
    plot(analysis / "distribution.png", rows)


def build(args):
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents or args.output.is_symlink():
        raise ValueError("Choose a separate output directory outside the source library")
    manifest = source / "metadata/manifest.csv"
    config = dict(source=str(source), manifest_sha256=digest(manifest), metadata_sha256=digest(args.metadata),
                  hours=args.hours, seed=args.seed, fps=FPS, control_mode=0)
    budget = math.floor(args.hours * FRAMES_PER_HOUR)
    clips = read_clips(manifest, args.metadata)
    selected = select(clips, budget, args.seed)
    rows = list(distribution(clips, selected))
    summary = dict(source=stats(clips), selected=stats(selected), target_frames=budget,
                   max_package_delta_pp=max(abs(r[-1]) for r in rows if r[0] == "package"))
    result = summary["selected"]
    print(f"{len(clips):,} -> {len(selected):,} clips, {result['frames']:,} frames ({result['hours']:.6f} h), "
          f"{result['groups']:,}/{summary['source']['groups']:,} groups, {result['mirror_percent']:.3f}% mirror time")
    print(f"Maximum package share change: {summary['max_package_delta_pp']:.4f} percentage points", flush=True)
    if args.dry_run:
        return summary

    # An identical rerun verifies the existing library and never replaces files.
    reuse = output.exists() and any(output.iterdir())
    if reuse:
        saved = output / "metadata/selection_config.json"
        if not saved.is_file() or json.loads(saved.read_text()) != config:
            raise ValueError(f"Refusing to overwrite {output}. Choose a new --output.")
        if {p.name for p in (output / "motions").glob("*.npz")} != {Path(c.file).name for c in selected}:
            raise ValueError(f"Unexpected or missing clips in {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
        stage = Path(tmp) / "subset"
        (stage / "motions").mkdir(parents=True)
        link_dir = Path(os.path.relpath(source / "motions", output / "motions"))
        for c in track(selected, description="Validating General clips"):
            src = source / c.file
            if not check_existing(src, c.frames):
                raise ValueError(f"Invalid 50 Hz General clip: {src}")
            if reuse:
                target = output / c.file
                if not target.is_symlink() or not target.samefile(src):
                    raise ValueError(f"Incorrect link: {target}")
            else:
                (stage / c.file).symlink_to(link_dir / src.name)
        if not reuse:
            write_reports(stage, selected, config, summary, rows)
            stage.rename(output)
    print(f"{'Verified' if reuse else 'Created'} {output / 'motions'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Processed General library root")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_META, help="BONES-SEED category and mirror metadata")
    parser.add_argument("--hours", type=float, default=200, help="Maximum duration of whole clips at 50 Hz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Defaults to data/bones_general_<hours>h")
    parser.add_argument("--dry-run", action="store_true", help="Show metadata selection without reading NPZs or writing")
    args = parser.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0:
        parser.error("--hours must be finite and positive")
    if args.output is None:
        args.output = DATA / f"bones_general_{args.hours:g}h"
    try:
        build(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
