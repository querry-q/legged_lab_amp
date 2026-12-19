"""Exercise AMP command transitions with Isaac Lab's actual command timer."""

import importlib.util
import math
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


class TestTorsoUpright(unittest.TestCase):
    def test_torso_tilt_is_independent_of_heading_and_pelvis(self):
        angles = torch.deg2rad(torch.tensor([0.0, 6.0, -6.0, 12.0, 0.0, 180.0, 0.0]))
        roll = torch.zeros_like(angles)
        roll[6] = math.radians(6.0)
        yaw = torch.zeros_like(angles)
        yaw[4] = math.pi / 2
        torso = rewards.math_utils.quat_from_euler_xyz(roll, angles, yaw)
        pelvis = torso[3].expand_as(torso)
        data = SimpleNamespace(
            body_quat_w=torch.stack((pelvis, torso), dim=1),
            GRAVITY_VEC_W=torch.tensor([[0.0, 0.0, -1.0]]).repeat(len(angles), 1),
        )
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
        asset = SimpleNamespace(name="robot", body_ids=[1])
        score = rewards.torso_imu_upright(env, asset, math.radians(6.0))
        expected = torch.tensor([1.0, 0.607, 0.607, 0.136, 1.0, 0.0, 0.607])
        torch.testing.assert_close(score, expected, atol=0.001, rtol=0.0)
        torch.testing.assert_close(rewards.link_orientation(env, asset), 1 - (roll.cos() * angles.cos()).square())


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
        # Isaac Lab 3 reads these buffers through their torch views.
        for buffer in (robot.data.root_lin_vel_b, robot.data.root_ang_vel_b, robot.data.heading_w):
            buffer.torch = buffer.view_as(buffer)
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
        self.env = SimpleNamespace(scene=scene, device="cpu", num_envs=count, step_dt=0.02, sim=Mock(), extras={})
        self.env.common_step_counter = 0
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

    def test_delayed_curriculum_starts_walking_immediately_on_reset(self):
        term = self.term
        term.cfg.forward_stop_start_iteration = 3000
        self.env.common_step_counter = 71999
        term.reset(torch.arange(20))
        self.assertFalse(term._stop_pending.any())
        term.robot.write_joint_state_to_sim.assert_not_called()
        self.env.common_step_counter = 72000
        term.reset(torch.arange(20))
        self.assertTrue(term._stop_pending[:16].all())
        self.assertFalse(term._stop_pending[16:].any())
        self.assertFalse(term.is_standing_env[:16].any())
        self.assertTrue(((term.command[:16, 0] >= 0.55) & (term.command[:16, 0] <= 0.9)).all())
        self.assertTrue((term.command[:16, 1:] == 0).all())
        self.assertTrue(((term.time_left[:16] >= 1.8) & (term.time_left[:16] <= 3.0)).all())
        term.compute(3.01)
        self.assertTrue((term.command[:16] == 0).all())
        self.assertTrue(((term.time_left[:16] >= 1.5) & (term.time_left[:16] <= 2.5)).all())
        term.compute(2.51)
        self.assertTrue((term.command[:16, 0] == 0.3).all())
        self.assertEqual(term.robot.write_joint_state_to_sim.call_count, 1)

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

    def test_hops_and_single_support(self):
        sensor = SimpleNamespace(name="feet", body_ids=[0, 1])
        forces = torch.zeros(20, 4, 2, 3)
        forces[0, 0, :, 2] = 40  # Both feet touched down in only one of four physics steps.
        forces[1, :, 0, 2] = 40
        forces[1, 2:, 0, 2] = 0
        forces[1, 2:, 1, 2] = 40
        air = torch.zeros(20, 2)
        contact = torch.zeros_like(air)
        air[:5, 1] = 0.2
        contact[:5, 0] = 0.25
        contact[1, 1] = 0.1
        air[1, 1] = 0
        contact[2, 0] = 0.9
        contact[3, 0] = 0
        air[3, 0] = 0.2
        self.term.vel_command_b[:4, 0] = 0.6
        data = SimpleNamespace(net_forces_w_history=forces, current_air_time=air, current_contact_time=contact)
        self.env.scene.sensors = {"feet": SimpleNamespace(data=data)}
        flight = rewards.airborne_fraction(self.env, 1.0, sensor)
        torch.testing.assert_close(flight[:3], torch.tensor([0.75, 0.0, 1.0]))
        support = rewards.walking_single_support(self.env, "base_velocity", sensor, 0.4)
        torch.testing.assert_close(support[:5], torch.tensor([0.2, 0.0, 0.2, 0.0, 0.0]))

    def test_walking_rewards(self):
        sensor = SimpleNamespace(name="feet", body_ids=[0, 1])
        asset = SimpleNamespace(name="robot", body_ids=[0, 1])
        self.env.episode_length_buf = torch.full((20,), 10)
        self.term.vel_command_b[:] = 0.0
        self.term.vel_command_b[:5, 0] = 0.6
        data = SimpleNamespace(
            current_contact_time=torch.tensor([[2.0, 0.0]]).repeat(20, 1),
            current_air_time=torch.tensor([[0.0, 0.2]]).repeat(20, 1),
            last_air_time=torch.full((20, 2), 0.2),
        )
        self.env.scene.sensors = {"feet": SimpleNamespace(data=data)}
        pos = torch.zeros(20, 2, 3)
        pos[:, 1, 2] = 0.075
        self.env.scene["robot"].data.body_pos_w = pos
        data.current_air_time[1, 1] = 0.9
        args = (self.env, "base_velocity", sensor)
        self.assertEqual(rewards.walking_support_bonus(*args).sum(), 4)
        self.assertEqual(rewards.walking_clearance(*args, asset).sum(), 4)
        self.assertEqual(rewards.walking_single_support(*args, 0.4)[1], 0)
        data.current_contact_time[:] = torch.tensor([0.2, 0.01])
        self.assertEqual(rewards.walking_alternation(*args).sum(), 0)
        self.assertEqual(rewards.walking_alternation(*args).sum(), 0)
        data.current_contact_time[:] = torch.tensor([0.01, 0.2])
        self.env.episode_length_buf[1] = 1
        data.current_contact_time[2] = 0.01
        data.last_air_time[3, 0] = 0.02
        self.term.vel_command_b[4, 0] = 0.0
        self.assertEqual(rewards.walking_alternation(*args).sum(), 1)
