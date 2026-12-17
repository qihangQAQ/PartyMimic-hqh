"""PyTorch inference for XSoma's averaged 100-input G1 actor."""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from partymimic.rotations import quat_to_mat

from .config import CHECKPOINT, CONTROL_DT, DEFAULT_Q


class XSomaPolicy(nn.Module):
    """Stateless actor. The caller supplies the frame counter and previous raw action."""

    def __init__(self, checkpoint: Path = CHECKPOINT):
        super().__init__()
        self.register_buffer("default_q", torch.from_numpy(DEFAULT_Q))
        self.register_buffer("offsets", torch.tensor([0., -math.pi]))
        self.norm = nn.LayerNorm(512, eps=1e-6)
        self.layers = nn.ModuleList([nn.Linear(100, 512), nn.Linear(512, 256), nn.Linear(256, 128), nn.Linear(128, 29)])
        with np.load(checkpoint, allow_pickle=False) as params, torch.no_grad():
            def read(key, shape):
                key = f"avg/{key}"
                if key not in params:
                    raise ValueError(f"{checkpoint}: missing {key}")
                value = params[key]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"{checkpoint}: expected finite {key} with shape {shape}")
                return torch.from_numpy(value)

            for i, layer in enumerate(self.layers):
                # XSoma stores [in, out] and rounds both matmul inputs to BF16, accumulating in FP32.
                weight = read(f"{i}/w", (layer.in_features, layer.out_features))
                layer.weight.copy_(weight.T.bfloat16())
                layer.bias.copy_(read(f"{i}/b", layer.bias.shape))
            self.norm.weight.copy_(read("0/ln_g", self.norm.weight.shape))
            self.norm.bias.copy_(read("0/ln_b", self.norm.bias.shape))
        self.requires_grad_(False)

    def gait_phase(self, command, frame):
        """Left/right phases in radians. The clock continues through standing intervals."""
        t = torch.as_tensor(frame, dtype=command.dtype, device=command.device)
        phi = torch.fmod(t[..., None] * (2 * math.pi * CONTROL_DT) + self.offsets + math.pi, 2 * math.pi) - math.pi
        standing = (command[:, :2].norm(dim=-1) < .01) & (command[:, 2].abs() < .01)
        return torch.where(standing[:, None], math.pi, phi)

    def observation(self, qpos, qvel, last_action, command, frame, *, phase=None):
        """Batched MuJoCo free-joint state, heading command (vx, vy, yaw rate) and 1 Hz clock."""
        phi = self.gait_phase(command, frame) if phase is None else phase
        gravity = -quat_to_mat(qpos[:, 3:7])[:, 2]
        # XSoma orders yaw before the two linear commands. Angular velocity is already pelvis-local.
        return torch.cat((last_action, .25 * qvel[:, 3:6], command[:, 2:], command[:, :2], phi.cos(),
                          qpos[:, 7:] - self.default_q, .05 * qvel[:, 6:], gravity, phi.sin()), -1).clamp(-100, 100)

    def forward(self, obs):
        x = obs
        for i, layer in enumerate(self.layers):
            x = layer(x.bfloat16().float())
            if i == 0:
                x = self.norm(x)
            if i < len(self.layers) - 1:
                x = nn.functional.elu(x)
        return x
