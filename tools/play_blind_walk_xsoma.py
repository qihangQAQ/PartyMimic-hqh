"""Drive XSoma G1 BlindWalk v2 in flat-ground MuJoCo with live velocity plots.

    uv run python tools/play_blind_walk_xsoma.py
    uv run python tools/play_blind_walk_xsoma.py --ckpt path/to/0029.npz

Hold W/S, A/D and Q/E to move. Space stops, R resets, Esc exits.
"""

import argparse
from pathlib import Path

import glfw
import torch

from partymimic.g1_blind_walk_xsoma.config import CHECKPOINT
from partymimic.g1_blind_walk_xsoma.sim import XSomaSim

if __package__:
    from .play_dual import measured_velocity, run
else:
    from play_dual import measured_velocity, run


# Forward and left in m/s, counterclockwise yaw in rad/s, as in XSoma's viewer.
KEY_COMMANDS = {
    glfw.KEY_W: ( 1.0,  0.0,  0.0),
    glfw.KEY_S: (-0.6,  0.0,  0.0),
    glfw.KEY_A: ( 0.0,  0.5,  0.0),
    glfw.KEY_D: ( 0.0, -0.5,  0.0),
    glfw.KEY_Q: ( 0.0,  0.0,  1.0),
    glfw.KEY_E: ( 0.0,  0.0, -1.0),
}


class BlindWalkPlayback(XSomaSim):
    motion = None

    def measured_velocity(self):
        return measured_velocity(self.data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, default=CHECKPOINT, help="XSoma blind_walk_v2 NPZ with avg weights")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(f"Loading averaged XSoma policy from {args.ckpt}", flush=True)
    try:
        sim = BlindWalkPlayback(args.ckpt)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    run(sim, commands=KEY_COMMANDS, velocity_title=f"XSoma G1 BlindWalk v2 | {args.ckpt.name}")


if __name__ == "__main__":
    main()
