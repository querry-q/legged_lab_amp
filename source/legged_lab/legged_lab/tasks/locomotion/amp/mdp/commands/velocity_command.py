from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand

if TYPE_CHECKING:
    from legged_lab.managers import AnimationTerm

    from .commands_cfg import AmpVelocityCommandCfg


def _flat_tile_mask(terrain) -> torch.Tensor:
    """Identify flat tiles from explicit type IDs or Isaac Lab curriculum columns."""
    generator = terrain.cfg.terrain_generator
    names = list(generator.sub_terrains)
    type_ids = getattr(terrain, "terrain_types_idx", None)
    if type_ids is None:
        if not generator.curriculum:
            raise ValueError("Forward-stop training needs terrain type IDs or curriculum columns.")
        columns = terrain.terrain_types
        weights = columns.new_tensor([tile.proportion for tile in generator.sub_terrains.values()], dtype=torch.float)
        boundaries = torch.cumsum(weights / weights.sum(), dim=0)
        type_ids = torch.bucketize(columns / generator.num_cols + 0.001, boundaries, right=True)
    return type_ids == names.index("flat")


class AmpVelocityCommand(UniformVelocityCommand):
    """Velocity command that aligns to the reference-motion state on episode reset.

    On reset the robot is placed at a reference-motion frame (Reference State Initialization,
    ``reset_from_ref``), which also gives it that frame's root velocity. This command reads the
    **same reference frame** (from the animation term) and sets the command to match it, so the
    robot starts from a self-consistent state instead of being handed a random — often opposing
    — command. Optional flat-ground drills start from rest and override the first two commands.

    Reset alignment (all taken from the reference frame, converted to the base frame):
        * ``vel_command_b[:, :2]`` <- reference linear velocity in the base frame.
        * With ``heading_command``: ``heading_target`` <- ``wrap_to_pi(ref_yaw + ref_wz_b * tau)``
          so the heading P-controller produces a yaw command following the reference turn trend,
          then settles smoothly. ``tau`` is :attr:`cfg.reset_heading_lookahead`; ``ref_wz_b`` is
          clipped to :attr:`cfg.ranges.ang_vel_z` to reject reference-data spikes.
        * Only moving resets use reference alignment.

    Note:
        The animation buffers are (re)fetched in ``ManagerBasedAnimationEnv._reset_idx`` *before*
        ``super()._reset_idx`` runs the event/command managers, so both ``reset_from_ref`` and
        this command read the identical reference frame — no dependency on ``robot.data`` (which
        only reflects the written velocity after the next physics step).

        This module imports ``UniformVelocityCommand``, which pulls ``isaaclab.markers`` / pxr.
        It is only imported at runtime (after ``SimulationApp`` starts) via the string
        ``class_type`` path in :class:`AmpVelocityCommandCfg`.
    """

    cfg: AmpVelocityCommandCfg

    def __init__(self, cfg: AmpVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self._resetting = False
        self._stop_pending = torch.zeros_like(self.is_standing_env)
        self.flat_envs = torch.zeros_like(self.is_standing_env)
        if cfg.forward_stop_probability > 0.0:
            self.flat_envs = _flat_tile_mask(env.scene.terrain)

    def reset(self, env_ids=None):
        # Isaac Lab versions differ in when they increment command_counter.
        self._resetting = True
        try:
            return super().reset(env_ids)
        finally:
            self._resetting = False

    def _resample_command(self, env_ids: Sequence[int]):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).flatten()
        if env_ids.numel() == 0:
            return

        if not self._resetting:
            super()._resample_command(env_ids)
            if self.cfg.forward_stop_probability > 0.0:
                stop_ids = env_ids[self._stop_pending[env_ids]]
                self._stop_pending[stop_ids] = False
                self.is_heading_env[stop_ids] = False
                self.is_standing_env[stop_ids] = True
                self.vel_command_b[stop_ids] = 0.0
                self.time_left[stop_ids] = self.time_left[stop_ids].uniform_(*self.cfg.forward_stop_hold_time_range)
            return

        start_step = self.cfg.forward_stop_start_iteration * self.cfg.steps_per_iteration
        if self.cfg.forward_stop_probability > 0.0 and self._env.common_step_counter >= start_step:
            selected = self.flat_envs[env_ids] & (
                torch.rand(len(env_ids), device=self.device) < self.cfg.forward_stop_probability
            )
            # Replace pending state even when an episode ended before the planned stop.
            self._stop_pending[env_ids] = selected
            walk_ids = env_ids[selected]
            if walk_ids.numel() > 0:
                self._reset_standing_envs_to_default(walk_ids)
                self.is_standing_env[walk_ids] = False
                self.vel_command_b[walk_ids, 0] = self.time_left[walk_ids].uniform_(*self.cfg.forward_stop_speed_range)
                self.time_left[walk_ids] = self.time_left[walk_ids].uniform_(*self.cfg.forward_stop_walk_time_range)
            env_ids = env_ids[~selected]

        if self.cfg.reset_standing_from_default and env_ids.numel() > 0:
            super()._resample_command(env_ids)
            standing = self.is_standing_env[env_ids]
            if standing.any():
                self._reset_standing_envs_to_default(env_ids[standing])
            env_ids = env_ids[~standing]
        if env_ids.numel() > 0:
            self._align_to_reference(env_ids)

    def _reset_standing_envs_to_default(self, env_ids: torch.Tensor):
        robot: Articulation = self._env.scene[self.cfg.asset_name]

        self.vel_command_b[env_ids] = 0.0
        self.is_heading_env[env_ids] = False
        self.is_standing_env[env_ids] = True

        root_state = robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self._env.scene.env_origins[env_ids]
        root_state[:, 7:13] = 0.0
        robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        robot.write_root_velocity_to_sim(root_state[:, 7:13], env_ids=env_ids)

        joint_pos = robot.data.default_joint_pos[env_ids].clone()
        joint_vel = torch.zeros_like(robot.data.default_joint_vel[env_ids])
        robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

    def _align_to_reference(self, env_ids: torch.Tensor):
        animation_term: AnimationTerm = self._env.animation_manager.get_term(self.cfg.animation)

        # reference frame (index 0 is the current frame, matching reset_from_ref)
        ref_quat = animation_term.get_root_quat(env_ids)[:, 0, :]  # (N, 4)
        ref_lin_vel_w = animation_term.get_root_vel_w(env_ids)[:, 0, :]  # (N, 3), world frame
        ref_ang_vel_w = animation_term.get_root_ang_vel_w(env_ids)[:, 0, :]  # (N, 3), world frame

        # world -> base frame (same convention as deepmimic.mdp.observations.ref_root_ang_vel_b)
        ref_lin_vel_b = math_utils.quat_apply_inverse(ref_quat, ref_lin_vel_w)  # (N, 3)
        ref_ang_vel_b = math_utils.quat_apply_inverse(ref_quat, ref_ang_vel_w)  # (N, 3)

        # Clamp the aligned linear command to the configured command ranges (same rationale
        # as the ang_vel_z clamp below). The reference frame is a single instant: on turn /
        # side-step / pivot frames the body-frame v_x can spike well past what any *sustained,
        # straight* backward/forward walk reaches in the data (e.g. v_x ~ -2 m/s from a fast
        # turn-around). Because v_x/v_y are then latched for the whole resample window
        # (resampling_time_range), that transient spike becomes a several-second straight
        # command the discriminator has no matching demo for -- which the policy can only
        # satisfy by hopping. Clamping keeps the aligned command inside the imitable range;
        # with lin_vel_x lower-bounded at 0.0 (see G1AmpRoughEnvCfg), backward reference
        # frames collapse to a zero forward command rather than a phantom backward walk.
        self.vel_command_b[env_ids, 0] = ref_lin_vel_b[:, 0].clamp(
            self.cfg.ranges.lin_vel_x[0], self.cfg.ranges.lin_vel_x[1]
        )
        self.vel_command_b[env_ids, 1] = ref_lin_vel_b[:, 1].clamp(
            self.cfg.ranges.lin_vel_y[0], self.cfg.ranges.lin_vel_y[1]
        )
        # yaw placeholder; overwritten each step by the heading controller when heading_command
        self.vel_command_b[env_ids, 2] = ref_ang_vel_b[:, 2]

        if self.cfg.heading_command:
            # reference heading (yaw of the ref frame) plus a short look-ahead along the current
            # turn rate; clip the turn rate to the command range to reject reference-data spikes.
            ref_yaw = math_utils.euler_xyz_from_quat(ref_quat)[2]  # (N,)
            wz = ref_ang_vel_b[:, 2].clamp(self.cfg.ranges.ang_vel_z[0], self.cfg.ranges.ang_vel_z[1])
            self.heading_target[env_ids] = math_utils.wrap_to_pi(ref_yaw + wz * self.cfg.reset_heading_lookahead)
            self.is_heading_env[env_ids] = True

        # never zero out the aligned command on reset
        self.is_standing_env[env_ids] = False
