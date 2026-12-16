"""Play a G1 velocity motion in MuJoCo. Red is commanded, blue is measured (if available).

    uv run python tools/play_velocity_motion.py
    uv run python tools/play_velocity_motion.py --dir data/blind_walk_processed/test
    uv run python tools/play_velocity_motion.py --motion data/bones_processed/motions/walk_sideway_090_stop_001__A029.npz

Space pauses or resumes, Left/Right step while paused, R replays, Esc exits.
N/P select the next/previous clip, M picks a random clip. Drag to orbit, scroll to zoom.
"""

import argparse
import math
import random
import time
from pathlib import Path

import glfw
import mujoco
import numpy as np
from mjlab.scene import Scene

from partymimic.dual import read_control
from partymimic.env import make_scene_cfg
from partymimic.robot import get_robot

if __package__:
    from .velocity_plots import HISTORY_SECONDS, WHITE, VelocityPlots, draw_layout
else:
    from velocity_plots import HISTORY_SECONDS, WHITE, VelocityPlots, draw_layout


def load_clip(path: Path, robot):
    with np.load(path, allow_pickle=False) as data:
        joints = data["joint_pos"]
        if joints.ndim != 2 or joints.shape[1] != robot.num_joints:
            raise ValueError(f"{path}: expected joint_pos with {robot.num_joints} G1 joints")
        mode, command = read_control(data, path, len(joints))
        if mode != 1:
            raise ValueError(f"{path}: select a velocity motion (control_mode=1)")
        pos, quat = data["body_pos_w"], data["body_quat_w"]
        if pos.ndim != 3 or quat.ndim != 3 or not pos.shape[1] or not quat.shape[1]:
            raise ValueError(f"{path}: missing pelvis pose")
        # G1's free joint uses pelvis xyz and wxyz, followed by the recorded joint order.
        qpos = np.concatenate((pos[:, 0], quat[:, 0], joints), axis=1)
        if pos.shape[2] != 3 or quat.shape[2] != 4 or not np.isfinite(qpos).all():
            raise ValueError(f"{path}: invalid G1 pose data")
        actual = data.get("velocity_actual")
        if actual is not None and (actual.shape != command.shape or not np.isfinite(actual).all()):
            raise ValueError(f"{path}: expected finite velocity_actual {command.shape}")
        return qpos, command, data["fps"].item(), actual


class Player:
    def __init__(self, path: Path):
        self.paths = sorted(path.glob("*.npz")) if path.is_dir() else [path]
        if not self.paths:
            raise ValueError(f"No velocity motions in {path}")
        self.robot = get_robot("g1mj")
        self.select(random.randrange(len(self.paths)))
        self.model = Scene(make_scene_cfg(self.robot, 1), device="cpu").compile()
        self.data = mujoco.MjData(self.model)
        self.scene = mujoco.MjvScene(self.model, maxgeom=1000)
        self.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        self.options = mujoco.MjvOption()
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.camera.trackbodyid = self.model.body("robot/pelvis").id
        self.camera.distance = 2.8
        self.camera.azimuth = 120
        self.camera.elevation = -19

    @property
    def title(self):
        return f"PartyMimic | {self.paths[self.index].name} ({self.index + 1}/{len(self.paths)})"

    def select(self, index):
        self.index = index % len(self.paths)
        self.qpos, self.command, self.fps, self.actual = load_clip(self.paths[self.index], self.robot)
        seconds = min(HISTORY_SECONDS, math.ceil((len(self.command) - 1) / self.fps))
        limits = np.maximum(0.1, np.ceil(np.abs(self.command).max(axis=0) * 10.5) / 10)
        self.plots = VelocityPlots(self.fps, seconds, limits)
        self.frame = 0
        self.paused = False
        self.next_frame = time.monotonic() + 1 / self.fps

    def on_key(self, window, key, scancode, action, mods):
        if action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            elif key in (glfw.KEY_N, glfw.KEY_P, glfw.KEY_M) and len(self.paths) > 1:
                delta = 1 if key == glfw.KEY_N else -1
                if key == glfw.KEY_M:
                    delta = random.randrange(1, len(self.paths))
                self.select(self.index + delta)
                glfw.set_window_title(window, self.title)
                print(self.title, flush=True)
            elif key == glfw.KEY_SPACE:
                self.paused = not self.paused
                self.next_frame = time.monotonic() + 1 / self.fps
            elif key == glfw.KEY_R:
                self.frame = 0
                self.paused = False
                self.next_frame = time.monotonic() + 1 / self.fps
        if self.paused and action in (glfw.PRESS, glfw.REPEAT):
            if key == glfw.KEY_LEFT:
                self.frame = max(0, self.frame - 1)
            elif key == glfw.KEY_RIGHT:
                self.frame = min(len(self.qpos) - 1, self.frame + 1)

    def drag(self, window, x, y):
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.camera.azimuth -= (x - self.cursor[0]) * 0.3
            self.camera.elevation = min(89, max(-89, self.camera.elevation - (y - self.cursor[1]) * 0.3))
        self.cursor = x, y

    def zoom(self, window, dx, dy):
        self.camera.distance = min(20, max(0.4, self.camera.distance * 0.9**dy))

    def draw(self, width, height, context):
        # Kinematic playback only. Pose and plots always use the same NPZ row.
        self.data.qpos[:] = self.qpos[self.frame]
        self.data.time = self.frame / self.fps
        mujoco.mj_forward(self.model, self.data)
        if self.frame == 0:
            self.camera.lookat[:] = self.data.qpos[:3]
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        status = "Paused" if self.paused else "Playing"
        elapsed = f"{self.data.time:.2f} / {len(self.qpos) / self.fps:.2f} s"
        hint = "Space   Resume      Left / Right   Step" if self.paused else "Space   Pause"
        if len(self.paths) > 1 and not self.paused:
            hint += "     P/N   Prev/Next     M   Random"
        sidebar = draw_layout(width, height, self.scene, context,
                              (f"G1   /   {status}", (elapsed, WHITE)), (hint, ("R   Replay      Esc   Exit", WHITE)))
        actual = None if self.actual is None else self.actual[:self.frame + 1]
        self.plots.draw(sidebar, context, self.command[:self.frame + 1], actual)

    def run(self, window, context):
        self.cursor = glfw.get_cursor_pos(window)
        glfw.set_cursor_pos_callback(window, self.drag)
        glfw.set_scroll_callback(window, self.zoom)
        glfw.set_key_callback(window, self.on_key)
        self.next_frame = time.monotonic() + 1 / self.fps
        while not glfw.window_should_close(window):
            now = time.monotonic()
            if not self.paused and now >= self.next_frame:
                # Advance on the clip clock even if a render took more than 20 ms.
                steps = 1 + int((now - self.next_frame) * self.fps)
                self.frame = (self.frame + steps) % len(self.qpos)
                if self.frame < steps:
                    self.camera.lookat[:] = self.qpos[self.frame, :3]
                self.next_frame += steps / self.fps
            width, height = glfw.get_framebuffer_size(window)
            if width and height:
                self.draw(width, height, context)
                glfw.swap_buffers(window)
            delay = self.next_frame - time.monotonic()
            if self.paused:
                glfw.wait_events()
            elif delay > 0:
                glfw.wait_events_timeout(delay)
            else:
                glfw.poll_events()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--motion", type=Path, help="50 Hz G1 velocity motion (.npz)")
    group.add_argument("--dir", type=Path, default=Path("data/blind_walk_processed/motions"),
                       help="Directory of velocity clips, random start")
    args = parser.parse_args()
    if args.motion and args.motion.suffix != ".npz":
        parser.error("--motion requires a velocity .npz file")
    if not args.motion and not args.dir.is_dir():
        parser.error(f"Missing velocity clip directory: {args.dir}")
    try:
        player = Player(args.motion or args.dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if not glfw.init():
        raise SystemExit("GLFW could not open a display. Run from a graphical desktop.")
    context = None
    try:
        window = glfw.create_window(1280, 800, player.title, None, None)
        if not window:
            raise SystemExit("GLFW could not create a MuJoCo window.")
        glfw.set_window_size_limits(window, 800, 540, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        context = mujoco.MjrContext(player.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        print("Space pauses, Left/Right step, R replays, P/N prev/next, M random, Esc exits.", flush=True)
        player.run(window, context)
    finally:
        if context is not None:
            context.free()
        glfw.terminate()


if __name__ == "__main__":
    main()
