"""Training progress events and the terminal end of scripts/train.sh's log pipe."""

from __future__ import annotations

import json
import math
import os
import sys
from collections import deque
from contextlib import ExitStack
from time import monotonic

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text


_PREFIX = "@partymimic "
_LIVE = os.environ.get("PARTYMIMIC_LIVE") == "1"


def report(event: str, message: str = "", **fields):
    """Only CPU-side counters and already-aggregated metrics cross the pipe."""
    if _LIVE:
        payload = dict(event=event, message=message, time=monotonic(), **fields)
        print(_PREFIX + json.dumps(payload, ensure_ascii=False), flush=True)
    elif message:
        print(f"[train] {message}", flush=True)


def _duration(seconds):
    minutes, seconds = divmod(int(max(seconds, 0)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def _trend(values):
    if not values:
        return "—"
    lo, hi = min(values), max(values)
    ticks = "▁▂▃▄▅▆▇█"
    return "".join(ticks[round(7 * (v - lo) / (hi - lo))] if hi > lo else ticks[0] for v in values)


class TrainingPanel:
    def __init__(self, start, console):
        self.console = console
        self.title = f"PartyMimic · {start['robot']} · {start['interface']}"
        self.motion = start["motion"]
        self.log_dir = start["log_dir"]
        self.total = start["iterations"]
        self.phase_end = self.total
        self.started = self.since = start["time"]
        self.phase = start["message"]
        self.completed = self.count = self.target = 0
        self.clips = None
        self.kp_result = ""
        self.metrics = {}
        self.metrics_at = 0
        self.sparse_aux = start["kp_aux"]
        self.rewards = deque(maxlen=24)
        self.samples = deque(maxlen=51)

    def update(self, event):
        kind = event["event"]
        if kind == "stage":
            self.phase, self.since = event["message"], event["time"]
            self.count, self.target = 0, event.get("target", 0)
            self.clips = event.get("clips", self.clips)
            self.motion = event.get("motion", self.motion)
            self.completed = event.get("completed", self.completed)
            self.kp_result = event.get("kp_result", self.kp_result)
            self.phase_end = event.get("phase_end", self.total)
            self.samples.clear()
        elif kind == "count":
            self.count = event["count"]
        elif kind == "iteration":
            self.completed = event["completed"]
            if event["steady"]:
                self.samples.append((self.completed, event["time"], event["sim_steps"]))
        elif kind == "metrics":
            self.metrics = event["values"]
            self.metrics_at = event["completed"]
            reward = self.metrics["sim_rew"]
            if math.isfinite(reward):
                self.rewards.append(reward)

    def metric_table(self, title, keys):
        table = Table(title=title, expand=True, box=None, show_header=False, title_style="bold cyan")
        table.add_column()
        table.add_column(justify="right")
        for key in keys:
            value = self.metrics.get(key)
            label = "—"
            if value is not None and math.isfinite(value):
                label = f"{value:.1%}" if key == "term_frac" else f"{value:.4g}"
            table.add_row(key, label)
        return table

    def render(self):
        now = monotonic()
        elapsed = _duration(now - self.started)
        phase = f"{self.phase} · {_duration(now - self.since)}"
        if self.target:
            phase += f"   {self.count:,} / {self.target:,}"
        speed = "ETA 估算中" if self.phase != "训练结束" else "已结束"
        samples = tuple(self.samples)
        if len(samples) >= 2:
            first, last = samples[0], samples[-1]
            seconds = max(last[1] - first[1], 1e-9)
            rate = (last[0] - first[0]) / seconds
            sim_rate = (last[2] - first[2]) / seconds
            speed = f"{rate:.2f} it/s   {sim_rate:,.0f} steps/s   阶段 ETA {_duration((self.phase_end - self.completed) / rate)}"
        progress = Table.grid(expand=True, padding=(0, 1))
        progress.add_column(ratio=1)
        progress.add_column()
        progress.add_row(ProgressBar(total=self.total, completed=self.completed),
                         f"{self.completed:,} / {self.total:,}  ({100 * self.completed / max(self.total, 1):.1f}%)")
        motion = self.motion if self.clips is None else f"{self.motion} · {self.clips} clips"
        rows = [Text(f"Motion  {motion}"), Text(f"Logs    {self.log_dir}", style="dim"),
                progress, Text(f"总耗时 {elapsed}   {speed}"), Text(phase, style="bold yellow")]
        if self.kp_result:
            rows.append(Text(self.kp_result, style="green"))
        keys = ["wm_loss", "wm_err8", "pi_loss", "v_loss"]
        if self.sparse_aux:
            keys.append("kp_aux_rms")
        losses = self.metric_table("训练指标", keys)
        episodes = self.metric_table("回报与回合", ["sim_rew", "ep_len", "ep_ret_norm", "term_frac"])
        episodes.add_row("奖励趋势", Text(_trend(tuple(self.rewards)), style="green"))
        if self.console.width >= 80:
            tables = Table.grid(expand=True, padding=(0, 2))
            tables.add_column(ratio=1)
            tables.add_column(ratio=1)
            tables.add_row(losses, episodes)
            rows.append(tables)
        else:
            rows.extend((losses, episodes))
        if "velocity_share" in self.metrics:
            m = self.metrics
            for mode in ("general", "velocity"):
                rows.append(Text(f"{mode} {m[mode + '_share']:.1%}   回合长度 {m[mode + '_ep_len']:.1f}"
                                 f"   回报 {m[mode + '_ep_ret']:.3f}   终止 {m[mode + '_term_frac']:.1%}"
                                 f"   身体位置误差 {m[mode + '_body_err_m']:.3f} m"))
            rows.append(Text(f"速度误差   平面 {m['vel_xy_err']:.3f} m/s   转向 {m['vel_yaw_err']:.3f} rad/s"))
            if "vel_est_rmse" in m:
                rows.append(Text(f"基座平面速度估计 RMSE   {m['vel_est_rmse']:.4f} m/s"))
        rows.append(Text(f"指标统计至第 {self.metrics_at:,} 次迭代" if self.metrics_at else "等待首组训练指标", style="dim"))
        return Panel(Group(*rows), title=Text(self.title), border_style="blue")


def display(stream, log, console):
    panel = live = None
    with ExitStack() as stack:
        for line in stream:
            if not line.startswith(_PREFIX):
                log.write(line)
                # Diagnostics and tracebacks stay visible. Kernel listings and the
                # original periodic metric lines are available in full in stdout.log.
                if live and (line.startswith(("it ", "cuda_graph: captured", "--kp_skip: kp2q fit"))
                             or (line.startswith("Module ") and "load on device" in line)):
                    continue
                if live and line.startswith("Traceback (most recent call last):"):
                    stack.close()
                    live = None
                console.print(Text(line.rstrip("\n")), soft_wrap=True)
                continue
            event = json.loads(line[len(_PREFIX):])
            if event["message"]:
                log.write(f"[train] {event['message']}\n")
            if event["event"] == "start":
                panel = TrainingPanel(event, console)
                # Render in this process so elapsed time keeps advancing even if
                # a compiler or a CUDA call holds the trainer's Python thread.
                live = stack.enter_context(Live(console=console, get_renderable=panel.render, refresh_per_second=1,
                                                redirect_stdout=False, redirect_stderr=False))
            else:
                panel.update(event)
                if live and event["event"] == "stage":
                    live.refresh()


if __name__ == "__main__":
    try:
        with open(sys.argv[1], "w", buffering=1, encoding="utf-8") as log:
            display(sys.stdin, log, Console(highlight=False))
    except KeyboardInterrupt:
        raise SystemExit(130)
