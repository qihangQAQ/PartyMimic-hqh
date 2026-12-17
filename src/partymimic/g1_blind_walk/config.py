"""G1 BlindWalk configuration from the Unitree deployment and IsaacLab export."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg

from partymimic.motion import CONTROL_DT
from partymimic.robot import RobotSpec, get_robot

POLICY_DIR = Path(__file__).resolve().parents[3] / "data/legacy/g1_blind_walk"
# CtrlFSM.h and FSM.BlindWalk in robots/g1_29dof/config/config.yaml.
PHYSICS_DT = 0.001
MAX_TARGET_DELTA = 0.02  # radians per FSM tick
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)
HISTORY = 5
OBS_TERMS = (("base_ang_vel", 3), ("projected_gravity", 3), ("velocity_commands", 3),
             ("joint_pos_rel", 29), ("joint_vel_rel", 29), ("last_action", 29))


class _ExportLoader(yaml.SafeLoader):
    """IsaacLab serializes tuples and unused slice metadata with Python tags."""


for tag in ("tuple", "object/apply:builtins.slice"):
    _ExportLoader.add_constructor("tag:yaml.org,2002:python/" + tag, yaml.SafeLoader.construct_sequence)


@dataclass(frozen=True)
class BlindWalkConfig:
    # The i-th policy joint is motor policy_to_sdk[i]. PD gains use SDK order.
    policy_to_sdk: np.ndarray
    default_pos: np.ndarray
    action_scale: np.ndarray
    action_offset: np.ndarray
    obs_scale: np.ndarray
    command_limits: np.ndarray
    robot: RobotSpec


def _actuator(name, kp, kd, groups):
    group, = (g for g in groups.values() if any(re.fullmatch(p, name) for p in g["joint_names_expr"]))
    effort, = (limit for p, limit in group["effort_limit_sim"].items() if re.fullmatch(p, name))
    return BuiltinPositionActuatorCfg(target_names_expr=(name,), stiffness=kp, damping=kd,
                                      effort_limit=effort, armature=group["armature"])


def load_config() -> BlindWalkConfig:
    """Build an isolated robot spec, leaving the tracking robot's defaults intact."""
    params = POLICY_DIR / "params"
    if not params.is_dir():
        raise FileNotFoundError(
            f"Legacy Unitree BlindWalk assets are optional. Restore params/ and exported/ under {POLICY_DIR} "
            "or run tools/play_blind_walk_xsoma.py for the current teacher."
        )
    deploy = yaml.load((params / "deploy.yaml").read_text(), Loader=_ExportLoader)
    env = yaml.load((params / "env.yaml").read_text(), Loader=_ExportLoader)
    training = env["scene"]["robot"]
    base = get_robot("g1mj")
    names = base.joint_names
    order = np.asarray(deploy["joint_ids_map"])
    if tuple(training["joint_sdk_names"]) != names or sorted(order.tolist()) != list(range(29)):
        raise ValueError("Expected a 29-joint G1 SDK mapping")
    if deploy["step_dt"] != CONTROL_DT or env["sim"]["dt"] * env["decimation"] != CONTROL_DT:
        raise ValueError("BlindWalk requires a 50 Hz policy")

    obs = deploy["observations"]
    if tuple(obs) != tuple(name for name, _ in OBS_TERMS) or any(
        obs[name]["history_length"] != HISTORY or len(obs[name]["scale"]) != size or obs[name]["clip"] is not None
        for name, size in OBS_TERMS
    ):
        raise ValueError("Unexpected BlindWalk observation layout")
    scales = np.concatenate([obs[name]["scale"] for name, _ in OBS_TERMS])
    limits = deploy["commands"]["base_velocity"]["ranges"]
    limits = np.array([limits[key] for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
    act = deploy["actions"]["JointPositionAction"]
    default = np.asarray(deploy["default_joint_pos"])
    scale, offset = np.asarray(act["scale"]), np.asarray(act["offset"])
    if act["clip"] is not None or any(v.shape != (29,) for v in (default, scale, offset)):
        raise ValueError("Expected 29 unclipped joint position actions")

    sdk_order = np.argsort(order)
    home = dict(zip(names, default[sdk_order].tolist()))
    actuators = tuple(_actuator(name, kp, kd, training["actuators"]) for name, kp, kd in
                      zip(names, deploy["stiffness"], deploy["damping"], strict=True))

    def robot_cfg():
        cfg = base.robot_cfg()
        init = replace(cfg.init_state, pos=tuple(training["init_state"]["pos"]), joint_pos=home)
        art = EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=training["soft_joint_pos_limit_factor"])
        return replace(cfg, init_state=init, articulation=art)

    robot = replace(base, name="g1_blind_walk", robot_cfg=robot_cfg, default_joint_pos=home,
                    action_scale=dict(zip(names, scale[sdk_order].tolist())))
    return BlindWalkConfig(order, default, scale, offset, scales, limits, robot)
