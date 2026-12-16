"""Drive the G1 BlindWalk teacher on flat ground in native MuJoCo.

    uv run python tools/play_blind_walk.py
    uv run python tools/play_blind_walk.py --backend torchscript

Hold W/S to walk, A/D to sidestep, Q/E to turn. Space stops, R resets, Esc exits.
Red shows the command and blue shows the measured heading-frame velocity.
"""

import argparse

import glfw
import mujoco
import numpy as np
import torch
from mjlab.scene import Scene

from partymimic.env import make_scene_cfg, make_sim
from partymimic.g1_blind_walk.config import MAX_TARGET_DELTA, PHYSICS_DT, SUBSTEPS, load_config
from partymimic.g1_blind_walk.policy import BlindWalkPolicy

if __package__:
    from .play_dual import measured_velocity, run
else:
    from play_dual import measured_velocity, run


# Pelvis heading frame. Forward and left are positive, yaw is positive counterclockwise.
KEY_COMMANDS = {
    glfw.KEY_W: ( 0.5,  0.0,  0.0),
    glfw.KEY_S: (-0.6,  0.0,  0.0),
    glfw.KEY_A: ( 0.0,  0.5,  0.0),
    glfw.KEY_D: ( 0.0, -0.5,  0.0),
    glfw.KEY_Q: ( 0.0,  0.0,  1.0),
    glfw.KEY_E: ( 0.0,  0.0, -1.0),
}


class BlindWalkPlayback:
    motion = None  # The shared viewer runs in keyboard mode, without a reference.

    def __init__(self, backend="onnx"):
        cfg = load_config()
        self.policy = BlindWalkPolicy(cfg, backend)
        self.model = Scene(make_scene_cfg(cfg.robot, 1), device="cpu").compile()
        make_sim(cfg.robot).mujoco.apply(self.model)
        self.model.opt.timestep = PHYSICS_DT
        self.model.geom_friction[:, 0] = 1.0
        self.data = mujoco.MjData(self.model)
        # Verify both the SDK order of qpos/qvel and the separate actuator permutation.
        joints = [self.model.joint("robot/" + name).id for name in cfg.robot.joint_names]
        if (self.model.jnt_qposadr[joints].tolist() != list(range(7, 36)) or
                self.model.jnt_dofadr[joints].tolist() != list(range(6, 35))):
            raise ValueError("G1 state order does not match the BlindWalk SDK joint order")
        self.actuator_joints = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]] - 7
        if sorted(self.actuator_joints.tolist()) != list(range(29)):
            raise ValueError("Expected one actuator for each of the 29 G1 joints")
        self.reset()

    def _state(self):
        return torch.from_numpy(self.data.qpos).float()[None], torch.from_numpy(self.data.qvel).float()[None]

    def reset(self):
        self.frame = 0
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.ctrl[:] = self.data.qpos[7:][self.actuator_joints]
        mujoco.mj_forward(self.model, self.data)
        self.policy.reset(*self._state())

    def measured_velocity(self):
        return measured_velocity(self.data)

    def step(self, command):
        target = self.policy.step(*self._state(), command)[0].numpy()[self.actuator_joints]
        if not np.isfinite(target).all():
            raise ValueError("BlindWalk produced a non-finite joint target")
        # The deployed FSM slews each target from the last sent target at 1 kHz.
        ctrl = self.data.ctrl
        for _ in range(SUBSTEPS):
            ctrl += np.clip(target - ctrl, -MAX_TARGET_DELTA, MAX_TARGET_DELTA)
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.frame += 1


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("onnx", "torchscript"), default="onnx")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sim = BlindWalkPlayback(args.backend)
    run(sim, commands=KEY_COMMANDS, velocity_title=f"G1 BlindWalk ({args.backend})")


if __name__ == "__main__":
    main()
