"""Flat-ground BlindWalk simulation with independent MuJoCo-Warp worlds."""

import numpy as np
import torch
import warp as wp
from mjlab.scene import Scene
from mjlab.sim import Simulation

from partymimic.env import make_scene_cfg, make_sim
from partymimic.rotations import quat_to_mat

from .config import MAX_TARGET_DELTA, PHYSICS_DT, SUBSTEPS
from .policy import BlindWalkPolicy


def measured_velocity(qpos, qvel):
    """Heading-frame (vx, vy) and derivative of pelvis yaw, matching play_dual."""
    rot = quat_to_mat(qpos[:, 3:7])
    x, y, z = rot[:, :, 0].unbind(-1)
    norm2 = (x.square() + y.square()).clamp_min(1e-6)
    wx, wy, wz = (rot @ qvel[:, 3:6, None]).squeeze(-1).unbind(-1)
    vx, vy = qvel[:, :2].unbind(-1)
    return torch.stack(((x * vx + y * vy) / norm2.sqrt(), (x * vy - y * vx) / norm2.sqrt(),
                        wz - z * (x * wx + y * wy) / norm2), -1)


class BlindWalkSim:
    """Run all Torch operations on the Warp stream. No tracking environment or randomization."""

    def __init__(self, config, count, device):
        self.device = device
        scene = Scene(make_scene_cfg(config.robot, count), device=device)
        cfg = make_sim(config.robot)
        cfg.mujoco.timestep = PHYSICS_DT
        self.sim = Simulation(num_envs=count, cfg=cfg, model=scene.compile(), device=device)
        model = self.sim.mj_model
        scene.initialize(mj_model=model, model=self.sim.model, data=self.sim.data)
        self.sim.expand_model_fields(("geom_friction",))
        self.sim.model.geom_friction[:, :, 0] = 1.0
        joints = [model.joint("robot/" + name).id for name in config.robot.joint_names]
        order = model.jnt_qposadr[model.actuator_trnid[:, 0]] - 7
        if (model.jnt_qposadr[joints].tolist() != list(range(7, 36)) or
                model.jnt_dofadr[joints].tolist() != list(range(6, 35)) or
                sorted(order.tolist()) != list(range(29))):
            raise ValueError("Unexpected G1 SDK state or actuator layout")
        self.order = torch.as_tensor(order, device=device, dtype=torch.long)
        self.home = torch.tensor(model.key_qpos[0], device=device, dtype=torch.float32)
        # Each world has its own plane at the origin (env_spacing=0).
        self.qpos = wp.to_torch(self.sim.wp_data.qpos)
        self.qvel = wp.to_torch(self.sim.wp_data.qvel)
        self.ctrl = wp.to_torch(self.sim.wp_data.ctrl)
        self.policy = BlindWalkPolicy(config, backend="torchscript", device=device)
        self.reset()

    def reset(self, ids=None):
        env_ids = None if ids is None else torch.as_tensor(ids, device=self.device, dtype=torch.long)
        rows = slice(None) if ids is None else env_ids
        self.sim.reset(env_ids)
        self.qpos[rows] = self.home
        self.qvel[rows] = 0
        self.ctrl[rows] = self.home[7:][self.order]
        self.sim.forward()
        self.policy.reset(self.qpos, self.qvel, env_ids)

    @torch.no_grad()
    def rollout(self, commands: np.ndarray):
        """[world,time,3] -> pre-step qpos(36), applied cmd(3), actual(3), raw action(29)."""
        inputs = torch.as_tensor(commands.transpose(1, 0, 2).copy(), device=self.device, dtype=torch.float32)
        inputs.clamp_(self.policy.limits[:, 0], self.policy.limits[:, 1])
        trace = inputs.new_empty((*inputs.shape[:2], 71))
        for row, cmd in zip(trace, inputs):
            target = self.policy.step(self.qpos, self.qvel, cmd).index_select(1, self.order)
            torch.cat((self.qpos, cmd, measured_velocity(self.qpos, self.qvel), self.policy.last_action),
                      dim=1, out=row)
            for _ in range(SUBSTEPS):
                self.ctrl.add_((target - self.ctrl).clamp_(-MAX_TARGET_DELTA, MAX_TARGET_DELTA))
                self.sim.step()
        return trace.transpose(0, 1).contiguous().cpu().numpy()
