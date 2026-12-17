# G1 AMP MuJoCo sim2sim

## G1 Mode 15

The default `g1_29dof.yaml` and the Isaac Lab G1 AMP tasks use the 29-DoF
Mode 15 robot with rubber hands. The source is Unitree's
[`g1_29dof_mode_15.urdf`](unitree_model/G1/29dof/g1_29dof_mode_15.urdf)
and its adjacent meshes. The legacy 60x40 and BeyondMimic presets still
use their original revision 1.0 asset.

The Isaac Lab USD was generated with a floating base, merged fixed joints,
convex hull collision meshes and self-collision enabled. The actuator
configuration in `assets/unitree.py` supplies the PD gains and Mode 15
effort and velocity limits. The URDF has no pelvis collider, so AMP uses
torso contact and terrain-relative base height to detect falls.

The MuJoCo XML uses the same URDF with its floating joint enabled and
fixed links merged. It retains the AMP scene, motor controls, joint
damping, armature and friction. MuJoCo enforces joint effort limits.
The Isaac Lab velocity caps are not hard speed limits in MuJoCo.

This directory deploys the current repository task
`LeggedLab-Isaac-AMP-Rough-G1-Play-v0` in MuJoCo.

The maintained entrypoint is `deploy_mujoco_ame.py`. It matches the current
858-dimensional actor observation, including term-major five-frame
proprioceptive history and the 11 x 11 x 3 yaw-aligned terrain map.

## Dependencies

Install the lightweight deployment dependencies in the environment used to run
MuJoCo:

```bash
pip install mujoco numpy pyyaml torch
```

Add `pygame` only when gamepad control is needed:

```bash
pip install pygame
```

## Export the actor

RSL-RL training checkpoints contain the complete training policy container.
The sim2sim entrypoint consumes the TorchScript actor exported by the repository
play script.

Loading a checkpoint with `play.py` automatically writes:

```text
logs/rsl_rl/g1_amp_rough/<run>/exported/policy.pt
```

For example:

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/rsl_rl/play.py \
  --task LeggedLab-Isaac-AMP-Rough-G1-Play-v0 \
  --num_envs 64 \
  --viz kit \
  --checkpoint logs/rsl_rl/g1_amp_rough/2026-07-23_16-08-24/model_12800.pt
```

## Run sim2sim

The checkpoint path can be passed directly. The script resolves its sibling
`exported/policy.pt`:

```bash
CUDA_VISIBLE_DEVICES=2 
python AME_mujoco_sim2sim/deploy_mujoco_ame.py \
  --policy logs/rsl_rl/g1_amp_rough/2026-07-24_15-28-39/exported/policy.pt
```

Passing the export explicitly is equivalent:

```bash
CUDA_VISIBLE_DEVICES=2 python AME_mujoco_sim2sim/deploy_mujoco_ame.py \
  --policy logs/rsl_rl/g1_amp_rough/2026-07-23_16-08-24/exported/policy.pt
```

Useful options:

```bash
# Fixed velocity command: vx, vy, yaw rate
python AME_mujoco_sim2sim/deploy_mujoco_ame.py \
  --policy <policy-or-checkpoint> --command 0.5 0.0 0.0

# Gamepad command
python AME_mujoco_sim2sim/deploy_mujoco_ame.py --policy logs/rsl_rl/g1_amp_rough/2026-07-23_16-08-24/model_12800.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_ame.py --policy logs/rsl_rl/g1_amp_rough/2026-07-24_15-28-39/model_20200.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_ame.py --policy logs/rsl_rl/g1_amp_rough/2026-08-26_15-24-39/model_31400.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_ame.py --policy logs/rsl_rl/g1_amp_rough/2026-08-26_22-57-46/model_49999.pt --gamepad



python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-07-31_18-29-09/model_49999.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-03_18-43-02/model_63000.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-04_12-00-40/model_52000.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-05_18-16-47/model_21000.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-05_18-16-47/model_30000.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-05_18-16-47/model_49999.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-05_18-16-47/model_4200.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-12_17-40-05/model_30400.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-12_17-40-05/model_39200.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-13_14-49-51/model_5000.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-13_14-49-51/model_10000.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-13_14-49-51/model_15000.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-05_18-16-47/model_21000.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-08-14_12-15-56/model_54999.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-09-04_16-20-38/model_104998.pt --gamepad
python AME_mujoco_sim2sim/deploy_mujoco_no_ame.py  --policy logs/rsl_rl/g1_amp_flat/2026-09-04_16-20-38/model_62400.pt --gamepad
# Validate XML, observation dimension, JIT loading, and one inference
python AME_mujoco_sim2sim/deploy_mujoco_ame.py \
  --policy <policy-or-checkpoint> --dry-run

# Headless, faster-than-real-time execution
python AME_mujoco_sim2sim/deploy_mujoco_ame.py \
  --policy <policy-or-checkpoint> --headless --no-realtime
```

The other `deploy_*.py` files are legacy experiments from the original AME
repository and do not match this repository's current RSL-RL 5.x policy.
