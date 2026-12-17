"""Exercise AMP command transitions with Isaac Lab's actual command timer."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from _isaaclab_test_app import simulation_app

assert simulation_app is not None

MDP = Path(__file__).parents[1] / "legged_lab/tasks/locomotion/amp/mdp"


def _load(path):
    spec = importlib.util.spec_from_file_location(f"_amp_test_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


commands = _load(MDP / "commands/velocity_command.py")
configs = _load(MDP / "commands/commands_cfg.py")
rewards = _load(MDP / "rewards.py")


class _Scene(dict):
    pass


class TestForwardStop(unittest.TestCase):
    def setUp(self):
        count = 20
        robot = Mock()
        robot.data = SimpleNamespace(
            default_root_state=torch.zeros(count, 13),
            default_joint_pos=torch.zeros(count, 2),
            default_joint_vel=torch.zeros(count, 2),
            joint_pos=torch.ones(count, 2),
            joint_vel=torch.ones(count, 2),
            heading_w=torch.zeros(count),
            root_lin_vel_b=torch.zeros(count, 3),
            root_ang_vel_b=torch.zeros(count, 3),
        )
        scene = _Scene(robot=robot)
        scene.env_origins = torch.zeros(count, 3)
        generator = SimpleNamespace(
            num_cols=count,
            curriculum=True,
            sub_terrains={
                "flat": SimpleNamespace(proportion=0.8),
                "slope": SimpleNamespace(proportion=0.15),
                "random_rough": SimpleNamespace(proportion=0.05),
            },
        )
        scene.terrain = SimpleNamespace(
            cfg=SimpleNamespace(terrain_generator=generator), terrain_types=torch.arange(count)
        )
        self.env = SimpleNamespace(scene=scene, device="cpu", num_envs=count, step_dt=0.02)
        cfg = configs.AmpVelocityCommandCfg(
            asset_name="robot",
            heading_command=True,
            rel_heading_envs=1.0,
            rel_standing_envs=0.0,
            resampling_time_range=(10.0, 10.0),
            ranges=configs.AmpVelocityCommandCfg.Ranges(
                lin_vel_x=(0.3, 0.3), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0), heading=(0.0, 0.0)
            ),
            forward_stop_probability=1.0,
            reset_standing_from_default=True,
        )
        self.term = commands.AmpVelocityCommand(cfg, self.env)
        self.term._align_to_reference = Mock()
        self.env.command_manager = SimpleNamespace(
            get_term=lambda _: self.term, get_command=lambda _: self.term.command
        )

    def test_walk_hold_and_resume(self):
        term = self.term
        term.reset(torch.arange(20))
        self.assertEqual(term._align_to_reference.call_args.args[0].tolist(), [16, 17, 18, 19])
        self.assertEqual(term.robot.write_joint_state_to_sim.call_args.kwargs["env_ids"].tolist(), list(range(16)))
        self.assertTrue(((term.command[:16, 0] >= 0.55) & (term.command[:16, 0] <= 0.9)).all())
        self.assertTrue((term.command[:16, 1:] == 0).all())
        self.assertTrue(((term.time_left[:16] >= 1.8) & (term.time_left[:16] <= 3.0)).all())
        term.compute(3.01)
        self.assertTrue((term.command[:16] == 0).all())
        self.assertTrue(term.is_standing_env[:16].all())
        self.assertFalse(term.is_heading_env[:16].any())
        self.assertTrue(((term.time_left[:16] >= 1.5) & (term.time_left[:16] <= 2.5)).all())
        term.compute(2.51)
        self.assertTrue((term.command[:16, 0] == 0.3).all())
        self.assertFalse(term.is_standing_env[:16].any())
        self.assertEqual(term.robot.write_joint_state_to_sim.call_count, 1)

    def test_partial_reset_cancels_only_its_pending_stop(self):
        term = self.term
        term.reset(torch.tensor([0, 1]))
        term.cfg.forward_stop_probability = 0.35
        term.flat_envs[0] = False
        term.reset(torch.tensor([0]))
        self.assertFalse(term._stop_pending[0])
        self.assertTrue(term._stop_pending[1])

    def test_disabled_uses_reference_then_regular_commands(self):
        cfg = self.term.cfg
        cfg.forward_stop_probability = 0.0
        cfg.reset_standing_from_default = False
        term = commands.AmpVelocityCommand(cfg, self.env)
        term._align_to_reference = Mock()
        term.reset(torch.arange(20))
        term._align_to_reference.assert_called_once()
        self.assertTrue((term.time_left == 10.0).all())
        term.compute(10.01)
        self.assertTrue((term.command[:, 0] == 0.3).all())
        self.assertFalse(term._stop_pending.any())
        term.robot.write_joint_state_to_sim.assert_not_called()

    def test_settling_penalties(self):
        self.term.robot.data.root_lin_vel_b[:3, 0] = torch.tensor([0.2, 0.1, 0.0])
        self.term.vel_command_b[3, 2] = 0.5
        asset = SimpleNamespace(name="robot", joint_ids=[0, 1])
        ankle = rewards.settled_joint_vel_l2(self.env, asset, 0.2)
        posture = rewards.stand_still(self.env, flat_settling_speed=0.2)
        torch.testing.assert_close(ankle[:4], torch.tensor([0.0, 1.0, 2.0, 0.0]))
        torch.testing.assert_close(posture[:4], ankle[:4])
        self.assertEqual(ankle[19], 0.0)
        self.assertEqual(posture[19], 2.0)
