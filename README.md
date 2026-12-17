# PartyMimic

<p align="center">
  <a href="https://roboparty.github.io/PartyMimic/"><img src="docs/static/cover.gif" width="100%" alt="PartyMimic: a general, fast-to-train humanoid low-level controller, built for agents"></a>
</p>
<p align="center">
  <a href="https://roboparty.github.io/PartyMimic/"><img src="https://img.shields.io/badge/Project_Page-roboparty.github.io%2FPartyMimic-1f5fbf?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project page"></a>
</p>

**General humanoid motion tracking in minutes on one GPU.** One whole-body tracking policy for a 41 h motion library,
trained in about 30 min on a single RTX 4090, that tracks motions it has never seen, on Unitree G1 and RoboParty RP1.
Results, videos, ablations and the recipe: [project page](https://roboparty.github.io/PartyMimic/).

![Mean held-out error against training compute](docs/static/hero.png)

## Train

Linux x86_64, an NVIDIA GPU with a CUDA 12.8 driver, and [uv](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:Roboparty/PartyMimic.git partymimic && cd partymimic
uv sync                    # mjlab, MuJoCo Warp, torch 2.9.0 (CUDA 12.8)
tools/download_data.sh     # G1 and RP1 models, 40 LAFAN1 G1 clips
```

### PartyMimic: motion tracking (G1, RP1)

```bash
tools/data/build_library.sh g1        # 10,745 G1 clips -> data/motions/g1_mix (BONES-SEED is gated: hf auth login)
HHT=<human-humanoid-tools checkout> tools/data/build_library.sh rp1    # the same clips on RP1 -> data/motions/rp1_mix

bash scripts/train.sh logs/g1  --robot g1mj --motion_dir data/motions/g1_mix     # 12k iterations, ~30 min
bash scripts/train.sh logs/rp1 --robot rp1  --motion_dir data/motions/rp1_mix

mkdir -p deploy && uv run python tools/export_deploy_onnx.py logs/g1/last.pt deploy/g1.onnx   # + deploy/g1.yaml
SIM2REAL=<sim2real checkout, tools/sim2real.patch applied> bash scripts/eval.sh logs/g1/last.pt eval/g1 g1
```

`scripts/train.sh` shows a live terminal panel with startup phases, iteration progress and tracking metrics.
During first-time compilation the panel shows elapsed time. Metrics update every `--log_every` iterations (default 50).
The run directory contains the full `stdout.log` and `train_log.csv`. Redirecting stdout selects plain text.

Common options: `--ref_enc xattn` (cross-attention reference encoder; on 24 GB add `--pi_batch 1024`),
`--interface sparse5` (pelvis, torso, wrist and ankle poses instead of joint angles), `--terrain` (static boxes,
seats, stairs and walls inferred per clip and checked on the first run), `--pipeline` (two GPUs),
`--init <run>/last.pt` (fine-tune). `uv run python -m partymimic.train -h` lists all.

### XSoma G1 BlindWalk v2 in MuJoCo

From the project root, play the averaged policy from XSoma run `g1_blind_walk_v2_30min`.
The PyTorch player reads the original NPZ directly and runs in local MuJoCo without JAX,
the XSoma checkout, robot communication or motion recording.

```bash
uv run python tools/play_blind_walk_xsoma.py
uv run python tools/play_blind_walk_xsoma.py --ckpt checkpoints/g1_blind_walk_xsoma/0029.npz
```

Hold **W/S** for forward/backward (+0.2/−0.6 m/s), **A/D** for left/right (+0.5/−0.5 m/s),
and **Q/E** to turn left/right (+1/−1 rad/s). Combine keys to walk and turn. Release the keys
or press **Space** to stop, **R** to reset, and **Esc** to exit. The plots compare the command
(red) with measured pelvis velocity in the heading frame (blue) over the last 10 seconds.

Edit `KEY_COMMANDS` in `tools/play_blind_walk_xsoma.py` to change the step inputs.
The 50 Hz actor uses a 1 Hz gait clock and the previous raw action. The simulator uses
the XSoma G1 MJCF with mjlab's visual meshes and computes explicit PD torques every 5 ms.
Run the CPU checks with `uv run python -m unittest discover -s tests -p test_blind_walk_xsoma.py`.

### Convert BONES-SEED G1 to General motions

Run from the project root. The converter streams the archive on CPU and checks each clip
against `data/raw/bones/metadata/seed_metadata_v004.csv`. It includes mirrors and walking
motions. All output clips use 50 Hz and `control_mode=0` with no velocity command.

```bash
uv run python tools/data/generate_general_motion.py --limit 32  # optional preview in data/bones_general_preview/
uv run python tools/data/generate_general_motion.py             # full conversion
uv run python tools/data/generate_general_motion.py --resume    # after an interruption
```

The default source is `~/datasets/zry_20261215/zry_code/PartyMimic/data/raw/bones/g1.tar.gz`.
Override the paths with `--src`, `--metadata` and `--output`. The full run writes training clips
to `data/bones_general_processed/motions/` and clips shorter than 33 frames to the sibling
`short/` directory. See `metadata/manifest.csv`, `analysis/summary.json` and `analysis/issues.csv`
under the output directory. Resuming rereads the gzip stream and validates completed clips.

### Collect and inspect XSoma Basic velocity motions

The default teacher is XSoma BlindWalk v2 (0029, averaged weights). Run verification and
collection from the project root on a CUDA machine. Verification compares the batched
MuJoCo Warp controller with native playback and checks clock continuity and partial resets.
Use a fresh output directory for each run. The pilot uses a separate seed and directory.

```bash
uv run python tools/data/generate_velocity_motion.py --teacher xsoma --verify
uv run python tools/data/generate_velocity_motion.py --teacher xsoma --num_envs 30 --hours 0.5 --test_hours 0 \
  --clip_duration 20 --seed 1042 --output data/xsoma_velocity_pilot
uv run python tools/data/analyze_velocity_motion.py --root data/xsoma_velocity_pilot
uv run python tools/data/generate_velocity_motion.py --teacher xsoma --num_envs 1024 --hours 50 --test_hours 1.2 \
  --clip_duration 20 --seed 42 --output data/xsoma_velocity_basic
uv run python tools/data/analyze_velocity_motion.py --root data/xsoma_velocity_basic
uv run python tools/play_velocity_motion.py
uv run python tools/play_velocity_motion.py --dir data/xsoma_velocity_basic/test
uv run python tools/play_velocity_motion.py --motion data/xsoma_velocity_basic/motions/blind_train_000000.npz
```

Basic draws independent targets with 10% stand, 20% forward, 10% each backward, lateral,
turn, forward-turn and diagonal, 5% omnidirectional and 15% slow. Slow samples choose
forward, backward, sidestep or turn with equal probability and magnitude 0.05–0.30
(m/s or rad/s). Other single-axis commands use magnitudes 0.1–1.0, capped at 0.9 for
sideways translation. No dedicated stop/go cycles are inserted.

The viewer opens a random clip from `motions/` by default. **P/N** select the previous/next clip,
**M** picks another random clip, **R** replays, **Space** pauses and **Left/Right** step while paused.
Red shows the command and blue shows measured velocity when available.

The defaults assign 1,000 independent worlds to `motions/` and 24 to `test/` on flat ground.
Each world warms up for 2 s. Command segments last 0.5–15 s and include full stops, steps,
smooth changes and long holds. Splitting the recording every 20 s preserves the gait clock,
previous action and commands. Invalid clips trigger a reset and warm-up for the affected world.
The collector rounds each quota up to whole clips and replaces rejected recordings.
Use `--test_hours 0` for a single pool. This workflow writes only velocity motions and their reports.

Each 50 Hz NPZ has `control_mode=1`. Every row records the state and command used to compute
that row's action, before integration. The first pelvis xy and yaw are zero in each clip.

| Field | Shape | Convention |
| --- | --- | --- |
| `body_pos_w`, `body_quat_w` | T × 1 × 3, T × 1 × 4 | Pelvis position in metres, wxyz quaternion |
| `joint_pos` | T × 29 | G1 SDK order, radians |
| `velocity_command`, `velocity_actual` | T × 3 | Forward, left (m/s), yaw rate (rad/s) in pelvis heading coordinates |
| `teacher_action` | T × 29 | Raw actor output before clipping and scaling, in G1 SDK order for XSoma |
| `gait_phase` | T × 2 | XSoma left/right gait phases in radians, both π while standing |

`metadata/` contains the collection config with the joint mapping, a clip manifest, segment
schedule and rejection log. Negative segment starts refer to a command carried over from the
previous file. `analysis/` contains coverage plots, sample traces and tracking statistics.
The low-response check uses complete, non-overlapping 1 s windows starting 0.5 s after a
step or ramp ends and staying inside a single segment and clip. For pure translation it flags
commands ≥0.2 m/s whose mean measured velocity vector has magnitude <0.05 m/s. For pure
turns the thresholds are 0.4 and 0.1 rad/s respectively. Review `low_response.csv` for
frame ranges and `*_response_by_speed.csv` for rates. The check preserves the original clips.
The separate `*_axis_response.csv` reports single-axis commands down to 0.05, in bins of
0.05. It uses the signed velocity along the commanded direction, and counts windows below
25% of the requested magnitude, including reverse motion. The analyzer also checks XSoma
phases against the episode clock and verifies that train/test worlds are disjoint.

For the original Unitree teacher, pass `--teacher unitree` to the collector or use
`tools/play_blind_walk.py`. Both require the optional `exported/` and `params/` under
`data/legacy/g1_blind_walk/`. To recover the files from this repository's history, use
`mkdir -p data/legacy && git archive f338adf checkpoints/g1_blind_walk | tar -x -C data/legacy --strip-components=1`.
Analysis and playback of existing motion files work without these assets.

### G1 dual Transformer

Start a new run with labelled 50 Hz clips. Set `control_mode=0` for five-point tracking or
`control_mode=1` for velocity control with a per-frame `velocity_command` of shape `[T, 3]` (vx, vy, yaw rate).
The 70/30 split applies to both environments and policy batches.
The example uses the 200 h General subset and the XSoma Basic training clips. If the
subset is missing, run `uv run python tools/data/subset_general_motion.py --hours 200`
after the full General conversion.

```bash
run=logs/g1_dual_transformer_xsoma_basic
bash scripts/train.sh "$run" --robot g1mj \
  --general_motion_dir data/bones_general_200h/motions \
  --velocity_motion_dir data/xsoma_velocity_basic/motions \
  --interface sparse5_velocity --ref_enc dual_transformer --velocity_env_ratio 0.3 \
  --num_envs 512 --buffer_steps 256 --pi_batch 256 --wm_batch 512 \
  --vel_est_weight 1.0 --iterations 12000 --ckpt_every 2000
```

Pass both directories together for `sparse5_velocity`. The loader reads only top-level `*.npz` files
in each directory, checks the mode of each clip and loads General first, then Velocity, sorted by filename
within each directory. The sibling `short/` and `test/` directories stay out of training. For an existing
mixed library, replace both flags with `--motion_dir path/to/mixed`. Keep the same directories and file
order when resuming a run. Evaluation reads the saved paths unless you override them with `--motion_dir`.

The full 338 h library needs about 21 GiB for motion tensors alone. On a 24 GiB GPU, try a smaller
subset first to leave room for the simulator, networks and training buffers.

The shared Transformer reads 10 frames of 93 proprioceptive features. Both modes supervise the base velocity
estimate with the robot's measured heading-frame vx and vy. `--vel_est_weight` scales this MSE. Track
`vel_est_rmse` (m/s) for estimation and `vel_xy_err` and `vel_yaw_err` for command tracking.
The default 440 decoder inputs combine current proprioception (93), history (128), the detached estimate (2),
the selected attention output (128), masked tracking errors (87) and two mode flags.

```bash
uv run python tools/play_dual.py --checkpoint "$run/last.pt" --mode 0 --motion path/to/clip.npz
uv run python tools/play_dual.py --checkpoint "$run/last.pt" --mode 1
uv run python tools/export_deploy_onnx.py "$run/last.pt" "$run/policy.onnx"
```

The export also writes `policy.velocity.onnx`, which needs only proprioceptive history and a velocity command.
Existing MLP and `xattn` checkpoints keep their original architecture.

<details><summary>Project-page recipe (the results tables and <code>checkpoints/g1_mlp.pt</code>, <code>rp1_mlp.pt</code>)</summary>

```bash
uv run python tools/motion_prior.py data/motions/g1_mix data/motions/g1_mix_prior.npz --robot g1mj
R=(--obs_err kp --act_lag 0,0 --wrist_frame world --wrist_std 0 --wrist_ori_kernel 0
   --dr_solref "" --dr_armature "" --dr_damping "" --dr_torsion ""
   --reset_alloc lp --start_alloc lp --alloc_lambda 0.15 --alloc_last 1 --cover_win 100000000
   --motion_prior data/motions/g1_mix_prior.npz)
bash scripts/train.sh logs/g1_page --robot g1mj --motion_dir data/motions/g1_mix --seed 0 "${R[@]}"
# RP1: --robot rp1 --motion_dir data/motions/rp1_mix, the same prior file; sparse5: --interface sparse5, no --obs_err kp
```

</details>

### With load, contact and terrain: RP1 with DH116S hands

`--robot rp1h` is RP1 with DH116S hands (rigid in training) under the sparse keypoint command. Training adds what a
planner's commands meet in the world, seen by the world model and the critic but not by the policy: the clip's
terrain, a hidden payload of up to 2 kg per wrist, a virtual object squeezed between the hands and held by friction
alone (`--grip`: a hold flag in the observation, slip / drop / over-squeeze rewards, a load estimator from
proprioception), and the feet's torsional friction (`--dr_torsion`, on by default for RP1).

```bash
# RP1 clips in a directory of their own (its terrain is inferred for rp1h): the full BONES-SEED on RP1
tools/data/build_library.sh bones_full && HHT=<human-humanoid-tools checkout> tools/data/build_library.sh rp1_full
mkdir -p data/motions/rp1h_lib && find $PWD/data/motions/rp1_bones_full -name '*.npz' -exec ln -s -t data/motions/rp1h_lib {} +

B=(--robot rp1h --motion_dir data/motions/rp1h_lib --interface sparse5 --kp_skip --kp_aux 1 --terrain
   --std_scale 1.0 --act_lag 0,2 --dr_kp 0.8,1.2 --dr_kd 0.8,1.2 --ckpt_every 10000)
FT=(--kp_steps 0 --lr 1e-4 --pi_lr_mult 1 --lr_decay_ret 0 --lr_decay_by 0)
# 1. without the object: 200k iterations from scratch (10.8 h on one RTX 4090)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  bash scripts/train.sh logs/h_base "${B[@]}" --dr_torsion "" --iterations 200000
# 2. the held object: three 30k-iteration fine-tunes, each from the last (3 x 3.3 h)
I=logs/h_base/last.pt
for n in 1 2 3; do
  bash scripts/train.sh logs/h_grip$n "${B[@]}" "${FT[@]}" --grip --dr_torsion "" --iterations 30000 --init $I
  I=logs/h_grip$n/last.pt
done
# 3. foot torsional friction: 15k iterations (1.6 h)
bash scripts/train.sh logs/h_final "${B[@]}" "${FT[@]}" --grip --iterations 15000 --init $I
uv run python tools/export_deploy_onnx.py logs/h_final/last.pt deploy/rp1_dh116s.onnx   # + .yaml
```

`--init` widens a checkpoint for `--grip` or a new `--dr_*` term, one of the two at a time, hence the order.

The shipped checkpoint:

| File | Contents |
|---|---|
| [`checkpoints/rp1_dh116s.onnx`](checkpoints/rp1_dh116s.onnx) + [`.yaml`](checkpoints/rp1_dh116s.yaml) | deploy policy (28 body joints, 50 Hz) |
| [`checkpoints/rp1_dh116s.pt`](checkpoints/rp1_dh116s.pt) | policy, world model, critic (for `--init`) |
| [`assets/rp1_dh116s/`](assets/rp1_dh116s) | URDF with meshes, training MJCF (hands rigid, primitive collision shapes) |

ONNX inputs, history H = 10: `proprio` [H·90] (joint pos − default, joint vel, root angular velocity, projected
gravity, previous action), `root_quat_hist` [H·8] (robot and reference root quaternions), `ref_kp` [11·6·7] (world
position + wxyz quaternion of pelvis, torso, wrists and ankles at the current and 10 future frames), `hold` [H]
(1: squeeze-hold the object between the hands). Outputs: `action` [28] and `load_est` [3] (friction / 50 N,
squeeze / 50 N, slip speed in m/s). The policy does not drive the fingers; close them with their own controller
while `hold` is 1. Step 3 brings the stance-foot yaw rate at gait start from 1.07 to 0.26 rad/s (simulated at
torsion 0.01) with crate lifts unchanged.

## License

Code: MIT ([LICENSE](LICENSE)); derived from BlinkMimic, supermimic_vibed and InstantTrack (MIT). The checkpoints and
motion libraries follow the licenses of their datasets. Sources, attribution and terms:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
