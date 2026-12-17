"""Interactive MuJoCo playback for a G1 sparse5_velocity checkpoint.

    uv run python tools/play_dual.py --checkpoint MODEL.pt --mode 0 --motion CLIP.npz
    uv run python tools/play_dual.py --checkpoint MODEL.pt --mode 1

Hold W/S, A/D and Q/E to drive. Space clears the command, R resets, Esc exits.
In mode 1, red shows the command and blue shows measured pelvis velocity.
Drag with the left mouse button to orbit the robot and scroll to zoom.
"""

import argparse
import time
from pathlib import Path

import glfw
import mujoco
import numpy as np
import torch
from mjlab.scene import Scene

from partymimic import dual, networks
from partymimic.dr import XiLayout
from partymimic.env import DECIMATION, make_scene_cfg, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import CONTROL_DT, MotionLib, load_npz
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_quat, quat_to_mat

if __package__:
    from .play import add_keypoints
    from .velocity_plots import BLUE, RED, WHITE, LiveVelocityPlots, draw_layout
else:
    from play import add_keypoints
    from velocity_plots import BLUE, RED, WHITE, LiveVelocityPlots, draw_layout


# Edit these step commands in pelvis heading coordinates (vx m/s, vy m/s, yaw rad/s).
KEY_COMMANDS = {
    glfw.KEY_W: ( 0.45,  0.0,  0.0),
    glfw.KEY_S: (-1.0,  0.0,  0.0),
    glfw.KEY_A: ( 0.0, -0.5,  0.0),
    glfw.KEY_D: ( 0.0,  0.5,  0.0),
    glfw.KEY_Q: ( 0.0,  0.0, -1.0),
    glfw.KEY_E: ( 0.0,  0.0,  1.0),
}

# Some window systems deliver auto-repeat as successive releases and presses.
# Only bridge these rapid re-presses. A normal release takes effect immediately.
REPEAT_GAP = 0.05  # seconds


class Keyboard:
    def __init__(self, commands=KEY_COMMANDS):
        self.commands = commands
        self.held = set()
        self.last_release = {}
        self.repeat_until = {}
        self.reset = False

    def clear(self):
        self.held.clear()
        self.last_release.clear()
        self.repeat_until.clear()

    def on_key(self, window, key, scancode, action, mods):
        if action == glfw.RELEASE and key in self.held:
            self.held.remove(key)
            self.last_release[key] = time.monotonic()
        elif action == glfw.PRESS:  # Ignore repeats, including after a stop or reset.
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            elif key in (glfw.KEY_SPACE, glfw.KEY_R):
                self.clear()
                if key == glfw.KEY_R:
                    self.reset = True
            elif key in self.commands:
                now = time.monotonic()
                released = self.last_release.pop(key, None)
                if released is not None and now - released <= REPEAT_GAP:
                    self.repeat_until[key] = now + REPEAT_GAP
                self.held.add(key)

    def on_focus(self, window, focused):
        if not focused:
            self.clear()

    def command(self):
        now = time.monotonic()
        repeating = {key for key, until in self.repeat_until.items() if now < until}
        cmd = torch.zeros(1, 3)
        for key in self.held | repeating:
            cmd[0] += torch.tensor(self.commands[key])
        return cmd


def measured_velocity(data):
    """Signed pelvis heading velocities, matching dual.velocity_errors."""
    R = data.body("robot/pelvis").xmat.reshape(3, 3)
    x, y, z = R[:, 0]
    length_sq = x * x + y * y
    c, s = R[:2, 0] / np.sqrt(length_sq + 1e-9)
    vx, vy = data.qvel[:2]
    # Differentiate atan2(y, x) in world coordinates so pitch and roll do not bias yaw rate.
    wx, wy, wz = R @ data.qvel[3:6]
    yaw_rate = wz - z * (x * wx + y * wy) / max(length_sq, 1e-6)
    return c * vx + s * vy, c * vy - s * vx, yaw_rate


def load_motion(clip: Path, robot) -> MotionLib:
    kin = Kinematics(robot, "cpu")
    loader = robot.load_motion if clip.match(robot.motion_glob) else load_npz
    # The labelled 50 Hz loader preserves the exact number of training frames.
    labelled = False
    if clip.suffix == ".npz":
        with np.load(clip) as data:
            joints = data["joint_pos"]
            if joints.ndim != 2 or joints.shape[1] != robot.num_joints or len(joints) < 2:
                raise ValueError(f"{clip}: expected joint_pos with at least two frames of {robot.num_joints} joints")
            labelled = "control_mode" in data.files
    motion = MotionLib([str(clip)], kin, "cpu", loader, labelled=labelled)
    # --mode 0 always tracks poses, even for an unlabelled clip or one labelled
    # for velocity during training. Never use the file's velocity command here.
    motion.control_mode = torch.zeros_like(motion.clip_start)
    motion.velocity_command = torch.zeros(motion.num_frames, 3)
    motion.set_interface(dual.INTERFACE, robot.tracked_bodies)
    return motion


class Playback:
    """Single native MuJoCo simulation, with an optional display-only reference."""

    def __init__(self, checkpoint: Path, clip: Path | None):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        args = ck.get("args", {})
        if args.get("interface") != dual.INTERFACE or args.get("robot") != "g1mj":
            raise ValueError("Expected a g1mj checkpoint trained with --interface sparse5_velocity")
        robot = get_robot("g1mj")
        self.pi = networks.load_tracking_policy(ck, robot, None, None, "cpu")
        self.goal_frames = args["goal_frames"]
        self.q0 = torch.tensor(robot.default_joint_pos_list())
        self.alpha = torch.tensor(robot.action_scale_list())

        scene = Scene(make_scene_cfg(robot, 1), device="cpu")
        self.motion = load_motion(clip, robot) if clip is not None else None
        if self.motion is not None:
            self.mdp = MDP(self.motion.kin, self.motion, self.q0, XiLayout(robot, "cpu").dim, robot.sensing)
            self.xi = torch.zeros(1, self.mdp.xi_dim)
            self.ref = torch.cat((self.motion.root_p, mat_to_quat(self.motion.root_R), self.motion.q), -1).numpy()
            add_keypoints(scene, robot)
        self.model = scene.compile()
        make_sim(robot).mujoco.apply(self.model)
        self.model.geom_friction[:, 0] = 1.0  # Match the evaluation environment.
        self.data = mujoco.MjData(self.model)
        # G1 has a free pelvis. Actuator order differs from the policy's joint order.
        self.actuator_joints = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]] - 7
        self.reset()

    def reset(self):
        self.frame = 0
        self.hist = None
        self.prev = torch.zeros(1, self.model.nu)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        if self.motion is not None:
            m = self.motion
            self.data.qpos[:] = self.ref[0]
            self.data.qpos[7:] = m.q[0].clamp(m.kin.q_lo, m.kin.q_hi).numpy()
            self.data.qvel[:3] = m.root_v[0].numpy()
            self.data.qvel[3:6] = m.root_w_local[0].numpy()
            self.data.qvel[6:] = m.qd[0].numpy()
            self.data.ctrl[:] = self.data.qpos[7:][self.actuator_joints]
        mujoco.mj_forward(self.model, self.data)

    def state(self):
        q = torch.from_numpy(self.data.qpos).float()[None]
        v = torch.from_numpy(self.data.qvel).float()[None]
        R = quat_to_mat(q[:, 3:7])
        # Free-joint angular velocity is local, MDP.obs expects world coordinates.
        w = (R @ v[:, 3:6, None]).squeeze(-1)
        return q[:, :3], R, v[:, :3], w, q[:, 7:], v[:, 6:]

    def measured_velocity(self):
        return measured_velocity(self.data)

    def step(self, command):
        if self.motion is None:
            q = torch.from_numpy(self.data.qpos).float()
            v = torch.from_numpy(self.data.qvel).float()
            obs = torch.cat((q[7:] - self.q0, v[6:], v[3:6], -quat_to_mat(q[3:7])[2], self.prev[0]))[None]
        else:
            f = torch.tensor([self.frame])
            obs = self.mdp.obs(self.state(), self.prev, self.xi, f)

        if self.hist is None:
            self.hist = obs[:, None].repeat(1, self.pi.hist, 1)
        else:
            self.hist = torch.cat((self.hist[:, 1:], obs[:, None]), dim=1)
        if self.motion is None:
            self.prev = self.pi.velocity_action(self.hist, command)
        else:
            self.prev = self.pi(self.hist, self.motion.goal(f, self.goal_frames))
        self.data.ctrl[:] = (self.q0 + self.alpha * self.prev[0]).numpy()[self.actuator_joints]
        mujoco.mj_step(self.model, self.data, nstep=DECIMATION)
        mujoco.mj_forward(self.model, self.data)
        self.frame += 1

    def finished(self):
        return self.motion is not None and (
            self.frame >= len(self.ref) - 1 or self.mdp.termination(self.state(), torch.tensor([self.frame])).item()
        )


class Viewer:
    def __init__(self, window, sim):
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.camera.trackbodyid = sim.model.body("robot/pelvis").id
        self.camera.distance = 3.2 if sim.motion is not None else 2.8
        self.camera.azimuth = 120
        self.camera.elevation = -12 if sim.motion is not None else -19
        self.scene = mujoco.MjvScene(sim.model, maxgeom=1000)
        self.plots = None
        if sim.motion is None:
            self.plots = LiveVelocityPlots(round(1 / CONTROL_DT))
            self.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        self.options = mujoco.MjvOption()
        self.ghost = mujoco.MjData(sim.model) if sim.motion is not None else None
        self.ghost_options = mujoco.MjvOption()
        self.ghost_options.sitegroup[:] = 0  # Green sites belong only to the controlled robot.
        self.perturb = mujoco.MjvPerturb()
        self.cursor = glfw.get_cursor_pos(window)
        glfw.set_cursor_pos_callback(window, self.drag)
        glfw.set_scroll_callback(window, self.zoom)

    def drag(self, window, x, y):
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.camera.azimuth -= (x - self.cursor[0]) * 0.3
            self.camera.elevation = min(89, max(-89, self.camera.elevation - (y - self.cursor[1]) * 0.3))
        self.cursor = x, y

    def zoom(self, window, dx, dy):
        self.camera.distance = min(20, max(0.4, self.camera.distance * 0.9**dy))

    def update(self, sim):
        if sim.frame == 0:
            self.camera.lookat[:] = sim.data.qpos[:3]
        mujoco.mjv_updateScene(sim.model, sim.data, self.options, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        if self.ghost is not None:
            self.ghost.qpos[:] = sim.ref[sim.frame]
            mujoco.mj_forward(sim.model, self.ghost)
            first = self.scene.ngeom
            mujoco.mjv_addGeoms(sim.model, self.ghost, self.ghost_options, self.perturb,
                                mujoco.mjtCatBit.mjCAT_DYNAMIC, self.scene)
            for i in range(first, self.scene.ngeom):
                self.scene.geoms[i].rgba[:] = (0.20, 0.55, 1.0, 0.38)

    def draw(self, width, height, context):
        if self.plots is None:
            mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scene, context)
            return
        sidebar = draw_layout(width, height, self.scene, context,
                              ("G1   /   Keyboard", ("Command", RED), ("Measured", BLUE)),
                              ("W/S   Vx     A/D   Vy     Q/E   Yaw", ("Space   Stop     R   Reset     Esc   Exit", WHITE)))
        self.plots.draw(sidebar, context)


def run(sim, *, commands=KEY_COMMANDS, velocity_title="Velocity"):
    # The passive viewer's key callback lacks release events. Own this window
    # so commands respond to press, release and focus changes on the control thread.
    if not glfw.init():
        raise SystemExit("GLFW could not open a display. Run from a graphical desktop.")
    context = None
    try:
        velocity = sim.motion is None
        mode = velocity_title if velocity else "Five-point tracking"
        window = glfw.create_window(1280, 800, f"PartyMimic | {mode}", None, None)
        if not window:
            raise SystemExit("GLFW could not create a MuJoCo window.")
        if velocity:
            glfw.set_window_size_limits(window, 800, 540, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        context = mujoco.MjrContext(sim.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        viewer = Viewer(window, sim)
        keys = Keyboard(commands)
        glfw.set_key_callback(window, keys.on_key)
        glfw.set_window_focus_callback(window, keys.on_focus)
        hint = "Hold W/S, A/D, Q/E to drive. Space stops." if velocity else "Blue = reference, green = robot landmarks."
        print(f"{hint} R resets, Esc exits.", flush=True)
        while True:
            start = time.monotonic()
            glfw.poll_events()
            if glfw.window_should_close(window):
                break
            if keys.reset:
                sim.reset()
                if velocity:
                    viewer.plots.reset()
                keys.reset = False
            # Sample immediately after polling so render time cannot expire a repeat.
            if velocity:
                command = keys.command()
            viewer.update(sim)
            width, height = glfw.get_framebuffer_size(window)
            if width and height:
                viewer.draw(width, height, context)
                glfw.swap_buffers(window)
            if velocity:
                sim.step(command)
                viewer.plots.update(command[0].numpy(), sim.measured_velocity())
            elif sim.finished():
                sim.reset()
            else:
                sim.step(None)
            time.sleep(max(0, CONTROL_DT - (time.monotonic() - start)))
    finally:
        if context is not None:
            context.free()
        glfw.terminate()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path, help="G1 sparse5_velocity checkpoint (.pt)")
    parser.add_argument("--mode", required=True, type=int, choices=(0, 1), help="0 = motion, 1 = keyboard")
    parser.add_argument("--motion", type=Path, help="One retargeted G1 .npz or .csv clip for mode 0")
    args = parser.parse_args()
    if args.mode == 0 and args.motion is None:
        parser.error("--mode 0 requires --motion")
    if args.mode == 1 and args.motion is not None:
        parser.error("--mode 1 does not take --motion")
    if args.motion and args.motion.suffix not in (".npz", ".csv"):
        parser.error("--motion must be a retargeted G1 .npz or .csv clip")
    torch.set_num_threads(1)  # Single-robot inference, no large batched operations.
    try:
        sim = Playback(args.checkpoint, args.motion)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    run(sim)


if __name__ == "__main__":
    main()
