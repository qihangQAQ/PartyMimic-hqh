"""Play one checkpoint and reference clip together in the native MuJoCo viewer."""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import torch
from mjlab.scene import Scene

import partymimic.networks as networks
from partymimic import dual, grip, terrain
from partymimic.dr import XiLayout
from partymimic.env import DECIMATION, TrackingSim, make_scene_cfg, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import CONTROL_DT, MotionLib, load_npz, sparse5_bodies
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_quat, quat_to_mat


def add_keypoints(scene, robot):
    """Attach landmarks to the display model in the policy's sparse5 order (after the pelvis)."""
    for i, index in enumerate(sparse5_bodies(robot.tracked_bodies)[1:]):
        name = robot.tracked_bodies[index]
        body = scene.spec.body(f"robot/{name}")
        pos = (0, 0, 0)
        if i == 0:  # Head orientation comes from the torso; draw it at the head when the model locates it.
            pos = next((g.pos for g in body.geoms if g.name == "robot/head_collision"), pos)
        body.add_site(name=f"point_{name}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                      pos=pos, size=[0.085 if i == 0 else 0.052], rgba=[0.2, 1, 0.1, 1], group=0)
        body.add_site(name=f"direction_{name}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                      fromto=[*pos, pos[0] + 0.15, pos[1], pos[2]], size=[0.011], rgba=[0.2, 1, 0.1, 1], group=0)


def show_frame(viewer, model, data, ghost, options, perturb, reference_qpos, env):
    frame = env.f.item()
    with viewer.lock():
        data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
        data.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
        data.time = frame * CONTROL_DT
        mujoco.mj_forward(model, data)
        ghost.qpos[:] = reference_qpos[frame]
        mujoco.mj_forward(model, ghost)
        scene = viewer.user_scn
        scene.ngeom = 0
        mujoco.mjv_addGeoms(model, ghost, options, perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
        for i in range(scene.ngeom):
            scene.geoms[i].rgba[:] = (0.20, 0.55, 1.0, 0.38)
    viewer.sync()


@torch.no_grad()
def play_velocity(checkpoint: Path, velocity):
    """Native G1 MuJoCo playback from the standing keyframe, without any motion file."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["args"].get("interface") != dual.INTERFACE:
        raise SystemExit("--velocity requires a sparse5_velocity checkpoint")
    robot = get_robot("g1mj")
    pi = networks.load_tracking_policy(ck, robot, None, None, "cpu")
    model = Scene(make_scene_cfg(robot, 1), device="cpu").compile()
    make_sim(robot).mujoco.apply(model)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    # Actuators are grouped by motor type. The policy uses simulation joint order.
    actuator_joints = model.jnt_qposadr[model.actuator_trnid[:, 0]] - 7
    q0 = torch.tensor(robot.default_joint_pos_list(), dtype=torch.float32)
    alpha = torch.tensor(robot.action_scale_list(), dtype=torch.float32)
    cmd = torch.tensor([velocity], dtype=torch.float32)
    prev, hist = torch.zeros_like(q0), None
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body("robot/pelvis").id
            viewer.cam.distance = 3.2
        viewer.set_texts((None, None, f"vx, vy, wz = {velocity}", None))
        while viewer.is_running():
            start = time.monotonic()
            q, v = torch.from_numpy(data.qpos).float(), torch.from_numpy(data.qvel).float()
            obs = torch.cat((q[7:] - q0, v[6:], v[3:6], -quat_to_mat(q[3:7])[2], prev))
            hist = obs.repeat(pi.hist, 1) if hist is None else torch.cat((hist[1:], obs[None]))
            prev = pi.velocity_action(hist[None], cmd)[0]
            data.ctrl[:] = (q0 + alpha * prev).numpy()[actuator_joints]
            mujoco.mj_step(model, data, nstep=DECIMATION)
            viewer.sync()
            time.sleep(max(0.0, CONTROL_DT - (time.monotonic() - start)))


@torch.no_grad()
def play(checkpoint: Path, clip: Path, loop: bool, keypoints: bool = False):
    dev = "cuda:0"
    print(f"Loading {checkpoint.name} and {clip.name}...", flush=True)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    args = ck["args"]
    robot = get_robot(args.get("robot", "g1"))
    grip.enabled = bool(args.get("grip"))
    terrain.enabled = bool(args.get("terrain"))
    networks.AMP_DTYPE = torch.bfloat16 if args.get("amp") == "bf16" else None
    loader = robot.load_motion if clip.match(robot.motion_glob) else load_npz
    if not clip.match(robot.motion_glob) and clip.suffix != ".npz":
        raise SystemExit(f"Expected {robot.motion_glob} or a retargeted .npz clip for {robot.name}")
    kin = Kinematics(robot, dev)
    motion = MotionLib([str(clip)], kin, dev, loader, labelled=args.get("interface") == dual.INTERFACE)
    motion.set_interface(args.get("interface", "joint"), robot.tracked_bodies, args.get("obs_err", "none"))
    if terrain.enabled:
        motion.set_terrain(str(clip.parent))
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev),
              XiLayout(robot, dev).dim, robot.sensing)
    pi = networks.load_tracking_policy(ck, robot, mdp, motion, dev)
    # The display scene can show the first pose while Warp compiles the physics kernels.
    sim_cfg = make_sim(robot)
    display_scene = Scene(make_scene_cfg(robot, 1), device="cpu")
    if keypoints:
        add_keypoints(display_scene, robot)
    model = display_scene.compile()
    sim_cfg.mujoco.apply(model)
    data, ghost = mujoco.MjData(model), mujoco.MjData(model)
    # One free base followed by the robot's joints, in the simulator's joint order.
    ref = torch.cat((motion.root_p, mat_to_quat(motion.root_R), motion.q), -1).cpu().numpy()
    data.qpos[:] = ref[0]
    mujoco.mj_forward(model, data)
    opts, perturb = mujoco.MjvOption(), mujoco.MjvPerturb()
    print("Opening MuJoCo viewer...", flush=True)
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body(f"robot/{robot.tracked_bodies[0]}").id
            viewer.cam.distance = 3.2
            viewer.cam.elevation = -12
        viewer.sync()
        viewer.set_texts((None, None, "Initializing GPU physics...", None))
        print("Initializing GPU physics. The first run compiles Warp kernels.", flush=True)
        env = TrackingSim(sim_cfg, 1, robot, motion, mdp, dev, eval_mode=True)
        if not viewer.is_running():
            return
        ids = torch.arange(1, device=dev)
        env.reset(ids, motion.clip_start)
        ref[:, :3] += env.scene.env_origins[0].cpu().numpy()
        if terrain.enabled:
            with viewer.lock():
                model.geom_size[:] = env.sim.model.geom_size[0].cpu().numpy()
                data.mocap_pos[:] = env.sim.data.mocap_pos[0].cpu().numpy()
                data.mocap_quat[:] = env.sim.data.mocap_quat[0].cpu().numpy()
        legend = "Solid: policy    Blue: reference"
        if keypoints:
            legend += "    Green: tracked landmarks"
        viewer.set_texts((None, None, legend, None))
        print(f"Playing {clip.name} on {robot.name}.", flush=True)
        hist = None
        while viewer.is_running():
            start = time.monotonic()
            show_frame(viewer, model, data, ghost, opts, perturb, ref, env)
            if env.done_eval.item():
                print(f"{'Tracking terminated' if env.failed_eval.item() else 'Clip complete'} at {data.time:.2f}s", flush=True)
                if not loop:
                    break
                env.reset(ids, motion.clip_start)
                env.done_eval.zero_()
                env.failed_eval.zero_()
                hist = None
                continue
            obs = env.observe().unsqueeze(1)
            hist = obs.repeat(1, args["hist"], 1) if hist is None else torch.cat((hist[:, 1:], obs), dim=1)
            env.step(pi(hist, motion.goal(env.f, args["goal_frames"])))
            time.sleep(max(0.0, CONTROL_DT - (time.monotonic() - start)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Training checkpoint (.pt)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--velocity", nargs=3, type=float, metavar=("VX", "VY", "WZ"),
                        help="Drive G1 without a motion file (m/s, m/s, rad/s)")
    source.add_argument("--motion", type=Path, help="One clip retargeted to the checkpoint's robot")
    parser.add_argument("--loop", action="store_true", help="Restart the clip when tracking ends")
    parser.add_argument("--keypoints", action="store_true", help="Mark the head, wrists and ankles on both robots")
    cli = parser.parse_args()
    if cli.velocity is not None:
        play_velocity(cli.checkpoint, cli.velocity)
    else:
        play(cli.checkpoint, cli.motion, cli.loop, cli.keypoints)
