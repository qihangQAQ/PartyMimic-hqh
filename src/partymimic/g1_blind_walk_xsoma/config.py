"""XSoma blind_walk_v2 controller constants in G1 SDK joint order."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = ROOT / "checkpoints/g1_blind_walk_xsoma/0029.npz"
ROBOT_XML = ROOT / "assets/g1_blind_walk_xsoma/g1_29dof.xml"
PHYSICS_DT = 0.005
SUBSTEPS = 4
CONTROL_DT = PHYSICS_DT * SUBSTEPS
ACTION_SCALE = 0.25
ACTION_CLIP = 100.0

DEFAULT_Q = np.array(
    [-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0]
    + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0], dtype=np.float32
)
_HIP_P = (40.179238471, 2.557889765)
_HIP_R = (99.098427777, 6.308801854)
_ANKLE = (28.501246196, 1.814445687)
_ARM = (14.250623098, 0.907222843)
_WRIST = (16.778327481, 1.068141502)
_LEG_GAINS = [_HIP_P, _HIP_R, _HIP_P, _HIP_R, _ANKLE, _ANKLE]
_ARM_GAINS = [_ARM] * 5 + [_WRIST] * 2
KP, KD = np.array(_LEG_GAINS * 2 + [_HIP_P, _ANKLE, _ANKLE] + _ARM_GAINS * 2, dtype=np.float32).T
EFFORT = np.array([88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25, 25, 25, 25, 25, 5, 5] * 2,
                  dtype=np.float32)
