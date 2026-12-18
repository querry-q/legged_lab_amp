from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.assets import RigidObject  # runtime class, guarded per v3 pattern
    from isaaclab.sensors import ContactSensor, RayCaster  # runtime classes, guarded per v3 pattern
    from isaaclab.envs import ManagerBasedRLEnv


def feet_orientation_l2(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize feet orientation not parallel to the ground when in contact.

    This is computed by penalizing the xy-components of the projected gravity vector.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]

    in_contact = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    # shape: (N, M)

    num_feet = len(sensor_cfg.body_ids)

    feet_quat = asset.data.body_quat_w[:, asset_cfg.body_ids, :]  # shape: (N, M, 4)
    gravity_vec_w = asset.data.GRAVITY_VEC_W.torch
    feet_proj_g = math_utils.quat_apply_inverse(
        feet_quat, gravity_vec_w.unsqueeze(1).expand(-1, num_feet, -1)  # shape: (N, M, 3)
    )
    feet_proj_g_xy_square = torch.sum(torch.square(feet_proj_g[:, :, :2]), dim=-1)  # shape: (N, M)

    return torch.sum(feet_proj_g_xy_square * in_contact, dim=-1)  # shape: (N, )


def stand_still_joint_deviation_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize offsets from the default joint positions when the command is very small."""
    command = env.command_manager.get_command(command_name)
    # Penalize motion when command is nearly zero.
    return mdp.joint_deviation_l1(env, asset_cfg) * (torch.norm(command[:, :2], dim=1) < command_threshold)


def _flat_stop_scale(env: ManagerBasedRLEnv, command_name: str, speed: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Ramp in quiet-standing penalties as the robot finishes braking."""
    if speed <= 0.0:
        raise ValueError("Stop settling speed must be positive.")
    term = env.command_manager.get_term(command_name)
    planar_speed = torch.linalg.vector_norm(term.robot.data.root_lin_vel_b[:, :2], dim=1)
    return (1.0 - planar_speed / speed).clamp(0.0, 1.0), term.flat_envs


def stand_still(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    flat_settling_speed: float | None = None,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    if flat_settling_speed is not None:
        settled, flat = _flat_stop_scale(env, command_name, flat_settling_speed)
        reward = torch.where(flat, reward * settled, reward)
    return reward * (cmd_norm < 0.1)


def settled_joint_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    flat_settling_speed: float,
    command_name: str = "base_velocity",
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize residual joint motion after stopping on a flat tile."""
    settled, flat = _flat_stop_scale(env, command_name, flat_settling_speed)
    stopped = torch.linalg.vector_norm(env.command_manager.get_command(command_name), dim=1) < command_threshold
    velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return velocity.square().sum(dim=1) * settled * (flat & stopped)


def feet_contact_without_command(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward both feet being in contact on every zero-command step."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    command_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return torch.sum(is_contact, dim=1).float() * (command_norm < command_threshold)


def fly(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return one when neither foot has a recent ground contact."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    is_contact = torch.max(torch.norm(net_contact_forces, dim=-1), dim=1)[0] > threshold
    return (~torch.any(is_contact, dim=-1)).float()


def airborne_fraction(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Count unsupported physics samples even when a foot touched down in the same control step."""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    supported = (forces.norm(dim=-1) > threshold).any(dim=-1)
    return (~supported).float().mean(dim=1)


def _walking_swing(env, command_name, sensor_cfg):
    data = env.scene.sensors[sensor_cfg.name].data
    air = data.current_air_time[:, sensor_cfg.body_ids]
    contact = data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return air.amax(dim=1), (contact.sum(dim=1) == 1) & moving


def walking_single_support(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Time the swing itself so a long preceding stand does not suppress the first step."""
    swing, active = _walking_swing(env, command_name, sensor_cfg)
    taper = (2.0 - swing / threshold).clamp(0.0, 1.0)
    return swing.clamp(max=threshold) * taper * active


def walking_support_bonus(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Encourage short single support phases while rejecting contact chatter and prolonged balance."""
    swing, active = _walking_swing(env, command_name, sensor_cfg)
    return (active & (swing >= 0.04) & (swing <= 0.4)).float()


def walking_clearance(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Use ankle height relative to the supporting ankle as a local clearance estimate."""
    swing, active = _walking_swing(env, command_name, sensor_cfg)
    heights = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2]
    air = env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids]
    delta = (heights[:, 0] - heights[:, 1]) * torch.sign(air[:, 0] - air[:, 1])
    return torch.exp(-torch.square((delta - 0.075) / 0.035)) * active * (swing <= 0.4)


def walking_alternation(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Count alternating landings after a real swing, excluding short taps and simultaneous landings."""
    data = env.scene.sensors[sensor_cfg.name].data
    contact = data.current_contact_time[:, sensor_cfg.body_ids]
    air = data.last_air_time[:, sensor_cfg.body_ids]
    landed = (contact > 0.0) & (contact < env.step_dt + 1.0e-8)
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    valid = landed.sum(dim=1) == 1
    valid &= (landed & (air >= 0.1) & (air <= 0.6)).any(dim=1) & moving
    side = landed[:, 0].int() - landed[:, 1].int()
    previous = getattr(env, "_amp_last_landing", None)
    if previous is None:
        previous = torch.zeros_like(side)
    previous = torch.where(moving & (env.episode_length_buf > 1), previous, 0)
    env._amp_last_landing = torch.where(valid, side, previous)
    return (valid & (previous * side == -1)).float()


def _command_active(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    return (torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])) > threshold


def _terrain_mode_mask(env: ManagerBasedRLEnv, terrain_mode: str) -> torch.Tensor:
    terrain_mode = terrain_mode.lower()
    mask_up, mask_down, _, _ = _resolve_stair_terrain_masks(env)
    if terrain_mode in ("all", "any"):
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if terrain_mode in ("up", "up_stairs", "upstairs"):
        return mask_up
    if terrain_mode in ("down", "down_stairs", "downstairs"):
        return mask_down
    if terrain_mode == "stairs":
        return mask_up | mask_down
    if terrain_mode == "flat":
        return ~(mask_up | mask_down)
    raise ValueError(f"Unsupported terrain_mode: {terrain_mode!r}.")


def _contact_mask(contact_sensor: ContactSensor, body_ids: list[int], threshold: float) -> torch.Tensor:
    if hasattr(contact_sensor.data, "net_forces_w_history"):
        forces = contact_sensor.data.net_forces_w_history[:, :, body_ids, :].norm(dim=-1).max(dim=1)[0]
    else:
        forces = contact_sensor.data.net_forces_w[:, body_ids, :].norm(dim=-1)
    return forces > threshold


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    terrain_mode: str = "all",
    max_single_support_time: float | None = None,
) -> torch.Tensor:
    """Reward biped single-support time, optionally gated by terrain type.

    The default arguments preserve the IsaacLab velocity reward behavior.  Rough
    stair tasks can scope the term to flat/up/down stairs and cap down-stair
    single-support duration to avoid learning long toe-supported steps.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    single_support_time = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    if max_single_support_time is not None:
        single_support_time = torch.clamp(single_support_time, max=max_single_support_time)
    reward = torch.clamp(single_support_time, max=threshold)
    reward *= _command_active(env, command_name, threshold=0.1)
    reward *= _terrain_mode_mask(env, terrain_mode)
    return reward


def down_stairs_single_support_time(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    contact_threshold: float = 1.0,
    grace_time: float = 0.4,
    time_scale: float = 0.06,
    command_threshold: float = 0.1,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Penalize excessive single-support duration on down-stair terrain."""
    if grace_time < 0.0:
        raise ValueError(f"grace_time must be non-negative, got {grace_time}.")
    if time_scale <= 0.0:
        raise ValueError(f"time_scale must be positive, got {time_scale}.")

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if hasattr(contact_sensor.data, "current_contact_time"):
        contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
        in_contact = contact_time > 0.0
    else:
        contact_time = torch.zeros((env.num_envs, len(sensor_cfg.body_ids)), device=env.device)
        in_contact = _contact_mask(contact_sensor, sensor_cfg.body_ids, contact_threshold)

    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    single_support_time = torch.max(torch.where(in_contact, contact_time, 0.0), dim=1)[0]
    excess_time = torch.relu(single_support_time - grace_time)
    penalty = torch.tanh(excess_time / time_scale)
    penalty *= single_stance
    penalty *= _terrain_mode_mask(env, "down_stairs")
    penalty *= _command_active(env, command_name, command_threshold)
    return penalty


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize feet hitting vertical obstacles with large horizontal contact force."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if hasattr(contact_sensor.data, "net_forces_w"):
        forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    else:
        forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].max(dim=1)[0]
    horizontal_force = torch.norm(forces[:, :, :2], dim=-1)
    vertical_force = torch.abs(forces[:, :, 2])
    return torch.any(horizontal_force > 5.0 * vertical_force, dim=1).float()


def foot_roll_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=[".*ankle_roll.*"]),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=[".*ankle_roll.*"]),
    contact_threshold: float = 1.0,
    roll_threshold: float = 0.05,
    roll_scale: float = 0.1,
    pitch_threshold: float = 0.05,
    pitch_scale: float = 0.15,
    cmd_y_sigma: float = 0.4,
    require_command: bool = True,
    only_down_stairs: bool = True,
    max_contact_time: float | None = 0.2,
    target_heel_first_pitch: float = 0.1,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Penalize sideways foot roll and guide early down-stair contact toward heel-first."""
    if roll_scale <= 0.0 or pitch_scale <= 0.0 or cmd_y_sigma <= 0.0:
        raise ValueError("roll_scale, pitch_scale, and cmd_y_sigma must be positive.")

    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = _contact_mask(contact_sensor, sensor_cfg.body_ids, contact_threshold)
    if max_contact_time is not None and hasattr(contact_sensor.data, "current_contact_time"):
        contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
        in_contact &= contact_time <= max_contact_time

    feet_quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
    num_envs, num_feet, _ = feet_quat_w.shape
    gravity_w = asset.data.GRAVITY_VEC_W
    gravity_w = gravity_w.torch if hasattr(gravity_w, "torch") else gravity_w
    if gravity_w.dim() == 1:
        gravity_w = gravity_w.expand(num_envs * num_feet, -1)
    else:
        gravity_w = gravity_w[:, None, :].expand(num_envs, num_feet, 3).reshape(num_envs * num_feet, 3)
    gravity_local = math_utils.quat_apply_inverse(feet_quat_w.reshape(-1, 4), gravity_w).reshape(
        num_envs, num_feet, 3
    )

    gx = gravity_local[:, :, 0]
    gy = gravity_local[:, :, 1]
    roll_penalty = torch.tanh(torch.relu(torch.abs(gy) - roll_threshold) / roll_scale)
    if target_heel_first_pitch > 0.0:
        target_gx = -torch.sin(torch.full_like(gx, target_heel_first_pitch))
        pitch_error = torch.abs(gx - target_gx)
        pitch_penalty = torch.tanh(torch.relu(pitch_error - pitch_threshold) / pitch_scale)
    else:
        pitch_penalty = torch.zeros_like(gx)

    penalty = torch.where(in_contact, roll_penalty + pitch_penalty, torch.zeros_like(roll_penalty))
    if only_down_stairs:
        penalty *= _terrain_mode_mask(env, "down_stairs").unsqueeze(-1)

    command = env.command_manager.get_command(command_name)
    penalty = penalty.sum(dim=-1) * torch.exp(-torch.abs(command[:, 1]) / cmd_y_sigma)
    if require_command:
        penalty *= _command_active(env, command_name, threshold=0.1)
    return penalty


def _link_gravity(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return normalized gravity in the selected link's local frame."""
    data = env.scene[asset_cfg.name].data
    link_quat = data.body_quat_w[:, asset_cfg.body_ids[0], :]
    gravity = data.GRAVITY_VEC_W
    return math_utils.quat_apply(math_utils.quat_conjugate(link_quat), getattr(gravity, "torch", gravity))


def link_orientation(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize non-flat link orientation using L2 squared kernel."""
    return _link_gravity(env, asset_cfg)[:, :2].square().sum(dim=1)


def torso_imu_upright(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, std: float) -> torch.Tensor:
    """Reward an upward IMU Z axis independently of heading. The angular width is in radians."""
    if std <= 0.0:
        raise ValueError("Torso upright reward requires a positive angular width.")
    # The Mode 15 IMU is aligned with torso_link. Near vertical, 1 - cos(tilt) is approximately tilt² / 2.
    cos_tilt = (-_link_gravity(env, asset_cfg)[:, 2]).clamp(-1.0, 1.0)
    return torch.exp((cos_tilt - 1.0) / std**2)


def base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalize base-height error relative to the terrain when a ray-caster is supplied."""
    asset: RigidObject = env.scene[asset_cfg.name]
    if sensor_cfg is None:
        adjusted_target_height = target_height
    else:
        sensor: RayCaster = env.scene[sensor_cfg.name]
        adjusted_target_height = target_height + torch.mean(sensor.data.ray_hits_w[..., 2], dim=1)
    return torch.square(asset.data.root_pos_w[:, 2] - adjusted_target_height)


def joint_deviation_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize selected joints departing from their default position."""
    asset: Articulation = env.scene[asset_cfg.name]
    error = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(error), dim=1)


def joint_deviation_l1_tolerance(
    env: ManagerBasedRLEnv,
    tolerance: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize only the portion of a joint deviation outside a symmetric deadband."""
    asset: Articulation = env.scene[asset_cfg.name]
    error = torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids])
    return torch.sum(torch.clamp(error - tolerance, min=0.0), dim=1)


def feet_close_xy_gauss(
    env: ManagerBasedRLEnv,
    threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std: float = 0.1,
) -> torch.Tensor:
    """Penalize feet whose lateral separation in the heading frame is below a threshold."""
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos_xy = asset.data.body_pos_w[:, asset_cfg.body_ids, :2]
    heading_w = asset.data.heading_w
    cos_heading = torch.cos(heading_w)
    sin_heading = torch.sin(heading_w)
    feet_y_b = -sin_heading.unsqueeze(1) * feet_pos_xy[:, :, 0] + cos_heading.unsqueeze(1) * feet_pos_xy[:, :, 1]
    feet_distance_y = torch.abs(feet_y_b[:, 0] - feet_y_b[:, 1])
    return torch.exp(-torch.clamp(threshold - feet_distance_y, min=0.0) / std**2) - 1.0


def _resolve_stair_terrain_masks(
    env: ManagerBasedRLEnv,
) -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor | None]:
    """Resolve per-env up/down-stair masks from IsaacLab terrain metadata when available."""
    device = env.device
    num_envs = env.scene.num_envs
    mask_up = torch.zeros(num_envs, dtype=torch.bool, device=device)
    mask_down = torch.zeros(num_envs, dtype=torch.bool, device=device)
    terrain = getattr(env.scene, "terrain", None)
    terrain_types = getattr(terrain, "terrain_types", None)
    terrain_origins = getattr(terrain, "terrain_origins", None)
    if terrain_types is None or terrain_origins is None:
        return mask_up, mask_down, [], None

    terrain_levels = getattr(terrain, "terrain_levels", None)
    terrain_types_idx = getattr(terrain, "terrain_types_idx", None)
    if terrain_levels is None or terrain_types_idx is None:
        return mask_up, mask_down, list(terrain_types), None

    terrain_types_idx = terrain_types_idx.to(device=device, dtype=torch.long)
    sub_idx_per_env = terrain_types_idx
    names = list(terrain_types)
    lower_names = [name.lower() for name in names]
    up_ids = torch.tensor(
        [idx for idx, name in enumerate(lower_names) if "stair" in name and "inv" not in name and "down" not in name],
        dtype=torch.long,
        device=device,
    )
    down_ids = torch.tensor(
        [idx for idx, name in enumerate(lower_names) if "stair" in name and ("inv" in name or "down" in name)],
        dtype=torch.long,
        device=device,
    )
    if len(up_ids) > 0:
        mask_up = (terrain_types_idx.unsqueeze(-1) == up_ids).any(dim=-1)
    if len(down_ids) > 0:
        mask_down = (terrain_types_idx.unsqueeze(-1) == down_ids).any(dim=-1)
    return mask_up, mask_down, names, sub_idx_per_env


def volume_points_penetration(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    tolerance: float = 0.0,
    normal_penalty_scale: float = 1.0,
    transition_penalty_scale: float = 1.0,
) -> torch.Tensor:
    """Penalize volume-point penetration into inflated virtual obstacles."""
    from legged_lab.sensors.volume_points.volume_points import VolumePoints

    volume_sensor: VolumePoints = env.scene.sensors[sensor_cfg.name]
    penetration = volume_sensor.data.penetration_offset.flatten(1, 2)
    penetration_depth = torch.norm(penetration, dim=-1)
    in_obstacle = (penetration_depth > tolerance).float()
    points_vel_norm = torch.norm(volume_sensor.data.points_vel_w.flatten(1, 2), dim=-1)
    weighted_penetration = normal_penalty_scale * in_obstacle * (points_vel_norm + 1.0e-6) * penetration_depth

    transition_penetration = volume_sensor.data.transition_penetration_offset.flatten(1, 2)
    transition_penetration_depth = torch.norm(transition_penetration, dim=-1)
    in_transition = (transition_penetration_depth > tolerance).float()
    weighted_penetration += (
        (transition_penalty_scale - normal_penalty_scale)
        * in_transition
        * (points_vel_norm + 1.0e-6)
        * transition_penetration_depth
    )
    return torch.sum(weighted_penetration, dim=-1)


def volume_points_penetration_feet(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    tolerance: float = 0.0,
    normal_penalty_scale: float = 1.0,
    transition_penalty_scale: float = 2.0,
    enable_terrain_foot_weights: bool = False,
    stairs_weight_min: float = 0.2,
    stairs_weight_max: float = 1.0,
    heel_weight_scale: float = 1.0,
) -> torch.Tensor:
    """Penalize foot volume-point penetration into inflated stair-edge cylinders."""
    from legged_lab.sensors.volume_points.volume_points import VolumePoints
    from legged_lab.sensors.volume_points.points_generator import grid3d_points_generator

    volume_sensor: VolumePoints = env.scene.sensors[sensor_cfg.name]
    penetration = volume_sensor.data.penetration_offset
    num_envs, num_bodies, num_points, _ = penetration.shape

    penetration_depth = torch.norm(penetration.flatten(1, 2), dim=-1)
    in_obstacle = (penetration_depth > tolerance).float()
    points_vel_norm = torch.norm(volume_sensor.data.points_vel_w.flatten(1, 2), dim=-1)
    weighted_penetration = normal_penalty_scale * in_obstacle * (points_vel_norm + 1.0e-6) * penetration_depth

    transition_penetration = volume_sensor.data.transition_penetration_offset.flatten(1, 2)
    transition_penetration_depth = torch.norm(transition_penetration, dim=-1)
    in_transition = (transition_penetration_depth > tolerance).float()
    weighted_penetration += (
        (transition_penalty_scale - normal_penalty_scale)
        * in_transition
        * (points_vel_norm + 1.0e-6)
        * transition_penetration_depth
    )

    if enable_terrain_foot_weights or heel_weight_scale != 1.0:
        points_cfg = volume_sensor.cfg.points_generator
        local_points = grid3d_points_generator(points_cfg).to(env.device)
        x_frac = (local_points[:, 0] - points_cfg.x_min) / (points_cfg.x_max - points_cfg.x_min + 1.0e-8)
        x_frac = x_frac.clamp(0.0, 1.0)

        env_w = torch.ones((num_envs, num_points), device=env.device)
        if enable_terrain_foot_weights:
            mask_up, mask_down, _, sub_idx_per_env = _resolve_stair_terrain_masks(env)
            weight_span = stairs_weight_max - stairs_weight_min
            w_toe_heavy = stairs_weight_min + weight_span * x_frac
            w_heel_heavy = stairs_weight_max - weight_span * x_frac
            w_mid_heavy = stairs_weight_min + weight_span * (1.0 - torch.abs(2.0 * x_frac - 1.0))
            env_w = w_mid_heavy.unsqueeze(0).repeat(num_envs, 1)
            if sub_idx_per_env is not None:
                env_w[mask_up] = w_toe_heavy.unsqueeze(0)
                env_w[mask_down] = w_heel_heavy.unsqueeze(0)
            else:
                env_w = w_heel_heavy.unsqueeze(0).repeat(num_envs, 1)

        if heel_weight_scale != 1.0:
            env_w *= (1.0 + (heel_weight_scale - 1.0) * (1.0 - x_frac)).unsqueeze(0)

        weighted_penetration = weighted_penetration.view(num_envs, num_bodies, num_points)
        weighted_penetration = (weighted_penetration * env_w.unsqueeze(1)).flatten(1, 2)

    return torch.sum(weighted_penetration, dim=-1)
