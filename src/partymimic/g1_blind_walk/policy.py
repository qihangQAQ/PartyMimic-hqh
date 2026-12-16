"""Unitree BlindWalk observation history and position targets, in simulation."""

from __future__ import annotations

import torch

from partymimic.rotations import quat_to_mat

from .config import HISTORY, OBS_TERMS, POLICY_DIR, BlindWalkConfig


class OnnxActor:
    """The real controller's fixed-batch ONNX model. TorchScript supports larger batches."""

    def __init__(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(POLICY_DIR / "exported/policy.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        inp, = self.session.get_inputs()
        out, = self.session.get_outputs()
        if (inp.name, inp.shape, out.name, out.shape) != ("obs", [1, 480], "actions", [1, 29]):
            raise ValueError("BlindWalk expects obs[1,480] -> actions[1,29]")

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        action, = self.session.run(["actions"], {"obs": obs.numpy()})
        return torch.from_numpy(action)


def load_actor(backend: str, device="cpu"):
    if backend == "torchscript":
        return torch.jit.load(str(POLICY_DIR / "exported/policy.pt"), map_location=device).eval()
    if backend == "onnx" and torch.device(device).type == "cpu":
        return OnnxActor()
    raise ValueError("Use onnx on CPU or torchscript on CPU/GPU")


class BlindWalkPolicy:
    """Input joints in G1 SDK order, actions in IsaacLab order, output targets in SDK order."""

    def __init__(self, config: BlindWalkConfig, backend="onnx", device="cpu"):
        self.actor = load_actor(backend, device)
        self.indices = torch.as_tensor(config.policy_to_sdk, device=device, dtype=torch.long)
        self.inverse = self.indices.argsort()
        self.default, self.scale, self.offset, self.obs_scale, self.limits = (
            torch.as_tensor(x, dtype=torch.float32, device=device) for x in
            (config.default_pos, config.action_scale, config.action_offset, config.obs_scale, config.command_limits)
        )
        self.widths = [width for _, width in OBS_TERMS]

    def _frame(self, qpos, qvel, command):
        # Free-joint qvel[3:6] is body-local. Project world gravity into that same frame.
        gravity = -quat_to_mat(qpos[:, 3:7])[:, 2]
        q = qpos[:, 7:].index_select(1, self.indices)
        dq = qvel[:, 6:].index_select(1, self.indices)
        cmd = command.clamp(self.limits[:, 0], self.limits[:, 1])
        return torch.cat((qvel[:, 3:6], gravity, cmd, q - self.default, dq, self.last_action), 1) * self.obs_scale

    def reset(self, qpos, qvel, env_ids=None):
        """Repeat the initial observation for selected rows of the full simulator state."""
        if env_ids is None:
            self.last_action = torch.zeros_like(qpos[:, 7:])
        else:
            self.last_action[env_ids] = 0
        first = self._frame(qpos, qvel, qpos.new_zeros((len(qpos), 3)))
        if env_ids is None:
            self.history = first[:, None].repeat(1, HISTORY, 1)
        else:
            self.history[env_ids] = first[env_ids, None]

    def observe(self, qpos, qvel, command):
        frame = self._frame(qpos, qvel, command)
        self.history = torch.cat((self.history[:, 1:], frame[:, None]), dim=1)
        # ObservationManager concatenates all five frames of each term, oldest first.
        return torch.cat([term.flatten(1) for term in self.history.split(self.widths, dim=2)], dim=1)

    @torch.no_grad()
    def step(self, qpos, qvel, command):
        self.last_action = self.actor(self.observe(qpos, qvel, command))
        return (self.offset + self.scale * self.last_action).index_select(1, self.inverse)
