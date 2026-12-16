"""Classify BONES-SEED v004 metadata without reading or extracting G1 trajectories.

  python tools/data/classify_bones.py [--metadata .../seed_metadata_v004.csv] [--out data/bones_processed]
  python tools/data/prepare_bones.py --src /path/to/g1.tar.gz
  python tools/data/analyze_bones.py

Use the same --out for all three commands. Use a separate output for each filter or smoothing experiment.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
DEFAULT_OUT = DATA / "bones_processed"
DEFAULT_META = DATA / "raw/bones/metadata/seed_metadata_v004.csv"
MODES = ("general", "velocity")
LABELS = ("package", "category", "content_type_of_movement", "content_uniform_style", "content_name")
MOVEMENTS = {"walking", "walking, turning", "turning", "standing idle", "standing", "standing, walking",
             "idle", "transition"}
# Positive matches on content_name. A neutral style alone also includes jogging, hands behind the back,
# one-legged idles, etc. Direction codes and mirror suffixes are unreliable for the physical direction.
FAMILIES = {
    "walk": r"walk_ff_(?:(?:start|loop|stop)_)?[0-9]{3}(?:_[LR])?|walk_180_R",
    "walking_turn": (r"walk_arc_c?cw_(?:start|loop|stop)_[LR]|turn_walk_\d{3}_[LR]|walk_180_turn_360_long_R"
                     r"|walk_ff_\d{3}_turn_\d{3}_walk_ff_\d{3}_[LR]|walk_random_R"),
    "in_place_turn": r"idle_turn_\d{3}_[LR](?:_long)?",
    "stand": r"idle_(?:right_R|left_L)",
    "weight_shift": r"idle_to_idle_(?:right_R|left_L)|idle_right_to_idle_R|idle_left_to_idle",
}
PACE = re.compile(r"_(normal_pace|very_slow|slow|very_fast|fast)$")


def classify(row, args):
    """Return a velocity family or the first exclusion reason for general."""
    if row["content_uniform_style"] != "neutral":
        return "", "style/" + row["content_uniform_style"]
    if row["package"] != "Locomotion" or row["category"] != "Basic Locomotion Neutral":
        return "", "category/" + row["category"]
    if row["content_type_of_movement"] not in MOVEMENTS:
        return "", "movement/" + row["content_type_of_movement"]
    if row["is_neutral"] not in ("1", "1.0") or row["content_all_rigplay_styles"] != "neutral":
        return "", "non_neutral"
    if row["content_props"] != "0" or row["content_complex_action"] != "0":
        return "", "props_or_complex"
    name = row["content_name"].removesuffix("_M")
    pace = PACE.search(name)
    if pace and pace[1] in args.exclude_pace:
        return "", "excluded_pace"
    if (args.only_name and not args.only_name.search(name)) or (args.exclude_name and args.exclude_name.search(name)):
        return "", "name_filter"
    base = PACE.sub("", name)
    for family, pattern in FAMILIES.items():
        if re.fullmatch(pattern, base):
            if family == "weight_shift" and args.no_weight_shifts:
                return "", "weight_shift"
            return family, ""
    return "", "other_action/" + base


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def catalog(args):
    dest = args.out / "metadata/classification.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".csv.tmp")
    labels = {field: Counter() for field in LABELS}
    counts, frames, families, reasons, excluded = (Counter() for _ in range(5))
    names = set()
    with args.metadata.open(encoding="utf-8-sig", newline="") as src, temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["move_g1_path", "source_frames", "control_mode", "mode", "family", "exclusion",
                         "content_name", "content_type_of_movement", "is_mirror"])
        for row in csv.DictReader(src):
            for field in LABELS:
                row[field] = row[field].strip()
                labels[field][row[field]] += 1
            path = row["move_g1_path"]
            # The training loader scans one flat directory. Never let two clips share a destination.
            stem = Path(path).stem
            if not path.startswith("g1/csv/") or not path.endswith(".csv") or stem in names:
                raise ValueError(f"Unexpected or duplicate G1 path: {path}")
            names.add(stem)
            family, reason = classify(row, args)
            mode = int(bool(family))
            n = int(row["move_duration_frames"])
            counts[MODES[mode]] += 1
            frames[MODES[mode]] += n
            if mode:
                families[family] += 1
            else:
                reasons[reason] += 1
                excluded[row["content_type_of_movement"]] += 1
            writer.writerow([path, n, mode, MODES[mode], family, reason, row["content_name"],
                             row["content_type_of_movement"], row["is_mirror"]])
    if not names:
        raise ValueError("Metadata contains no clips")
    state = args.out / "metadata/preparation.json"
    if state.exists() and json.loads(state.read_text())["catalog_sha256"] != digest(temp):
        raise SystemExit("Classification changed for an existing conversion. Choose a separate --out.")
    temp.replace(dest)
    summary = {"source": str(args.metadata.resolve()), "source_fps": args.fps_in, "total": len(names),
               "clips": counts, "hours": {k: v / args.fps_in / 3600 for k, v in frames.items()},
               "velocity_families": families, "excluded_by_reason": reasons,
               "excluded_by_movement": excluded, "labels": labels}
    save_json(args.out / "analysis/statistics/classification.json", summary)
    print(f"Metadata: {len(names):,} clips -> {dest}")
    for mode in MODES:
        print(f"  {mode}: {counts[mode]:,} clips, {frames[mode] / args.fps_in / 3600:.2f} h")
    print("  velocity families:", dict(families))
    return dest


def add_options(parser):
    parser.add_argument("--metadata", type=Path, default=DEFAULT_META, help="official seed_metadata_v004.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fps-in", type=float, default=120.0, help="G1 source frame rate (default 120)")
    parser.add_argument("--only-name", type=re.compile, help="restrict eligible content names using a regex")
    parser.add_argument("--exclude-name", type=re.compile, help="exclude matching names from velocity")
    parser.add_argument("--exclude-pace", action="append", default=[],
                        choices=["slow", "very_slow", "fast", "very_fast", "normal_pace"])
    parser.add_argument("--no-weight-shifts", action="store_true")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_options(parser)
    args = parser.parse_args()
    if not 0 < args.fps_in < float("inf"):
        parser.error("Expected a positive --fps-in")
    catalog(args)
