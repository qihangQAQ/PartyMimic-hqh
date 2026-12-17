"""Batched XSoma flat-ground teacher. Torch and Warp share the same CUDA stream."""

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from partymimic.g1_blind_walk.sim import measured_velocity

from .config import ACTION_CLIP, ACTION_SCALE, DEFAULT_Q, EFFORT, KD, KP, SUBSTEPS
from .policy import XSomaPolicy
from .sim import flat_model


class XSomaBatchSim:
    def __init__(self, checkpoint, count, device):
        self.device = device
        self.policy = XSomaPolicy(checkpoint).eval().to(device)
        self.home = torch.tensor([0., 0., .8, 1., 0., 0., 0., *DEFAULT_Q], dtype=torch.float32, device=device)
        self.kp, self.kd, self.effort = (torch.as_tensor(x, device=device) for x in (KP, KD, EFFORT))
        self.frame = torch.zeros(count, device=device, dtype=torch.long)
        self.last_action = torch.zeros(count, 29, device=device)
        # Upload the playback model directly so its solver, contact settings and motor limits are preserved.
        model = flat_model()
        self.model = mjw.put_model(model)
        self.data = mjw.make_data(model, nworld=count, nconmax=96, njmax=576)
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.ctrl = wp.to_torch(self.data.ctrl)
        self.reset()
        with wp.ScopedCapture() as capture:
            mjw.step(self.model, self.data)
        self.step_graph = capture.graph

    def reset(self, ids=None):
        rows = slice(None) if ids is None else torch.as_tensor(ids, device=self.device, dtype=torch.long)
        mask = torch.zeros_like(self.frame, dtype=torch.bool)
        mask[rows] = True
        mjw.reset_data(self.model, self.data, reset=wp.from_torch(mask))
        self.qpos[rows] = self.home
        self.qvel[rows] = 0
        self.ctrl[rows] = 0
        self.last_action[rows] = 0
        self.frame[rows] = 0

    @torch.no_grad()
    def rollout(self, commands: np.ndarray):
        """Pre-step state(36), command(3), measured velocity(3), raw action(29), phase(2)."""
        inputs = torch.as_tensor(commands.transpose(1, 0, 2).copy(), device=self.device, dtype=torch.float32)
        trace = inputs.new_empty((*inputs.shape[:2], 73))
        for row, cmd in zip(trace, inputs):
            phase = self.policy.gait_phase(cmd, self.frame)
            obs = self.policy.observation(self.qpos, self.qvel, self.last_action, cmd, self.frame, phase=phase)
            self.last_action = self.policy(obs)
            torch.cat((self.qpos, cmd, measured_velocity(self.qpos, self.qvel), self.last_action, phase),
                      dim=1, out=row)
            target = self.policy.default_q + ACTION_SCALE * self.last_action.clamp(-ACTION_CLIP, ACTION_CLIP)
            for _ in range(SUBSTEPS):
                tau = self.kp * (target - self.qpos[:, 7:]) - self.kd * self.qvel[:, 6:]
                self.ctrl.copy_(tau.clamp(-self.effort, self.effort))
                wp.capture_launch(self.step_graph)
            self.frame.add_(1)
        return trace.transpose(0, 1).contiguous().cpu().numpy()
