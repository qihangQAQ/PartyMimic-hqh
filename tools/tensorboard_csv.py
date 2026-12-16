"""Compare PartyMimic runs in TensorBoard while train.py appends to each train_log.csv."""

import argparse
import csv
import os
import tempfile
import time
from contextlib import ExitStack, closing
from pathlib import Path

from tensorboard import program
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


def tag(name):
    if name.startswith("general_"):
        return "General/" + name
    if name.startswith(("vel_", "velocity_")):
        return "Velocity/" + name
    return "Training/" + name


def update(stream, writer, columns, start=None):
    """Read only complete rows. Retry a partially written line on the next poll."""
    rows = []
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            stream.seek(offset)
            break
        row = next(csv.reader([line]))
        if not row:
            continue
        if row[0] == "iteration":
            columns[:] = row
            continue
        rows.append(dict(zip(columns, row, strict=True)))
    if not rows:
        return start
    if start is None:
        start = Path(stream.name).stat().st_mtime - float(rows[-1]["wall_h"]) * 3600
    for data in rows:
        step = int(data.pop("iteration"))
        values = [Summary.Value(tag=tag(k), simple_value=float(v)) for k, v in data.items()]
        timestamp = start + float(data["wall_h"]) * 3600
        writer.add_event(Event(step=step, wall_time=timestamp, summary=Summary(value=values)))
    writer.flush()
    return start


def find_runs(directories):
    """Accept individual run directories or a root containing multiple runs."""
    paths = {}
    for directory in directories:
        log = directory / "train_log.csv"
        matches = [log] if log.is_file() else sorted(directory.rglob("train_log.csv"))
        if not matches:
            raise ValueError(f"No train_log.csv in {directory}")
        for path in matches:
            paths[path.parent.resolve()] = path
    # Keep the directory name in the legend, including parents where needed for uniqueness.
    root = Path(os.path.commonpath([p.parent for p in paths]))
    return {str(folder.relative_to(root)): path for folder, path in paths.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="One or more training directories or a logs root")
    parser.add_argument("--port", type=int, default=6006)
    args = parser.parse_args()
    try:
        runs = find_runs(args.runs)
    except ValueError as exc:
        parser.error(str(exc))
    with tempfile.TemporaryDirectory(prefix="partymimic-tb-") as tmp, ExitStack() as stack:
        inputs = {}
        starts = {}
        for name, path in runs.items():
            stream = stack.enter_context(path.open())
            writer = stack.enter_context(closing(EventFileWriter(str(Path(tmp) / name))))
            inputs[name] = (stream, writer, [])
            starts[name] = update(*inputs[name])
            print(f"{name}  {path}", flush=True)
        tb = program.TensorBoard()
        tb.configure(argv=["tensorboard", "--logdir", tmp, "--host", "127.0.0.1",
                           "--port", str(args.port), "--reload_interval", "3", "--load_fast=false"])
        print(f"{tb.launch()}  (Ctrl+C to stop)", flush=True)
        while True:
            time.sleep(2)
            for name, source in inputs.items():
                starts[name] = update(*source, starts[name])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
