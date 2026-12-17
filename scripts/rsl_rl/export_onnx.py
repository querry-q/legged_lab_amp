"""Export an RSL-RL checkpoint to ONNX without running a play loop.

The exporter uses one headless CPU environment to recover the observation and
action dimensions required to construct the policy. Isaac Sim may still create
a small CUDA context while starting Kit, but the simulation, checkpoint, policy,
and ONNX tracing all stay on the CPU.

Example:
    python scripts/rsl_rl/export_onnx.py \
        --task LeggedLab-Isaac-AMP-Rough-G1-Play-v0 \
        --checkpoint logs/rsl_rl/g1_amp_rough/run_name/model_1000.pt
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


parser = argparse.ArgumentParser(description="Export an RSL-RL checkpoint to ONNX on the CPU.")
parser.add_argument("--task", type=str, default=None, help="Name of the registered task (required).")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used while constructing the environment.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Output ONNX path. Defaults to <checkpoint_dir>/exported/policy.onnx.",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, remaining_args = parser.parse_known_args()
if args_cli.task is None:
    parser.error("the following argument is required: --task")

# This script only exports. Keep both simulation tensors and model tensors on CPU,
# regardless of the task defaults or command-line launcher arguments.
args_cli.device = "cpu"
args_cli.headless = True
args_cli.enable_cameras = False

# Launch Kit before importing modules that depend on isaacsim/pxr.
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import contextlib
import importlib.metadata as metadata

import gymnasium as gym
from packaging import version
from rsl_rl.runners import OnPolicyRunner

try:
    from rsl_rl.runners import DistillationRunner
except ImportError:
    DistillationRunner = None

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_onnx,
    handle_deprecated_rsl_rl_cfg,
)

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import legged_lab.tasks  # noqa: F401

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

sys.argv = [sys.argv[0]] + remaining_args
installed_version = metadata.version("rsl-rl-lib")


def _resolve_checkpoint(agent_cfg: RslRlBaseRunnerCfg) -> str:
    """Resolve the requested checkpoint using the same rules as play.py."""
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint:
        return retrieve_file_path(args_cli.checkpoint)
    return get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)


def _resolve_output_path(checkpoint_path: str) -> str:
    """Return an absolute ONNX output path and create its parent directory."""
    if args_cli.output is None:
        output_path = os.path.join(os.path.dirname(checkpoint_path), "exported", "policy.onnx")
    else:
        output_path = os.path.abspath(os.path.expanduser(args_cli.output))

    if not output_path.lower().endswith(".onnx"):
        raise ValueError(f"--output must end with '.onnx', got: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    return output_path


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Construct the policy on CPU, restore its checkpoint, and export ONNX."""
    env = None
    try:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

        env_cfg.scene.num_envs = 1
        env_cfg.sim.device = "cpu"
        env_cfg.sim.use_fabric = not args_cli.disable_fabric
        agent_cfg.device = "cpu"
        env_cfg.seed = agent_cfg.seed

        checkpoint_path = _resolve_checkpoint(agent_cfg)
        output_path = _resolve_output_path(checkpoint_path)
        env_cfg.log_dir = os.path.dirname(checkpoint_path)

        print("[INFO] Export-only mode: CPU model, CPU simulation, one headless environment.")
        print(f"[INFO] Loading checkpoint: {checkpoint_path}")

        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
        if isinstance(env.unwrapped.cfg, DirectMARLEnvCfg):
            from isaaclab.envs import multi_agent_to_single_agent

            env = multi_agent_to_single_agent(env)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cpu")
        elif agent_cfg.class_name == "DistillationRunner":
            if DistillationRunner is None:
                raise ImportError("The installed rsl-rl-lib does not provide DistillationRunner.")
            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device="cpu")
        else:
            raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")

        runner.load(checkpoint_path, map_location="cpu")

        output_dir = os.path.dirname(output_path)
        output_filename = os.path.basename(output_path)
        if version.parse(installed_version) >= version.parse("4.0.0"):
            runner.export_policy_to_onnx(path=output_dir, filename=output_filename)
        else:
            policy = (
                runner.alg.policy
                if version.parse(installed_version) >= version.parse("2.3.0")
                else runner.alg.actor_critic
            )
            normalizer = getattr(policy, "actor_obs_normalizer", None) or getattr(
                policy, "student_obs_normalizer", None
            )
            export_policy_as_onnx(
                policy,
                normalizer=normalizer,
                path=output_dir,
                filename=output_filename,
            )

        if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError(f"ONNX export did not create a valid file: {output_path}")
        print(f"[INFO] ONNX export complete: {output_path}")
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
