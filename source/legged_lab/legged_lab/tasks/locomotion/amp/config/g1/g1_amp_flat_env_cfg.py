import copy
import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import FlatPatchSamplingCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils.configclass import configclass

import legged_lab.tasks.locomotion.amp.mdp as mdp
import legged_lab.terrains as terrain_gen
from legged_lab.tasks.locomotion.amp.config.g1.g1_amp_rough_env_cfg import (
    G1AmpRoughEnvCfg,
    G1AmpRoughEnvCfg_PLAY,
)


def _target_patches() -> dict[str, FlatPatchSamplingCfg]:
    return {
        "target": FlatPatchSamplingCfg(
            num_patches=50,
            patch_radius=[0.05, 0.10, 0.15, 0.20],
            max_height_diff=0.05,
        ),
    }


# Twenty columns give 16 flat, three sloped and one uneven column at every difficulty.
FLAT_SLOPE_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(8.0, 8.0),
    border_width=60.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.PerlinPlaneTerrainCfg(
            proportion=0.7,
            noise_scale=0.0,
            border_width=0.25,
            flat_patch_sampling=_target_patches(),
        ),
        "hf_pyramid_slope": terrain_gen.PerlinPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, 0.25),
            platform_width=1.5,
            border_width=1.0,
            flat_patch_sampling=_target_patches(),
        ),
        "random_rough": terrain_gen.PerlinPlaneTerrainCfg(
            proportion=0.15,
            noise_scale=[0.02, 0.06],
            noise_frequency=5,
            centering=True,
            border_width=0.25,
            flat_patch_sampling=_target_patches(),
        ),
    },
)


def _configure_flat(cfg: G1AmpRoughEnvCfg) -> None:
    """Share the first-stage terrain and blind walking policy between training and playback."""
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = copy.deepcopy(FLAT_SLOPE_TERRAINS_CFG)
    cfg.scene.terrain.max_init_terrain_level = 1
    cfg.commands.base_velocity.reset_standing_from_default = True

    # Center the height reward and fall check under the base, including on slopes.
    scanner = cfg.scene.height_scanner
    scanner.prim_path = "{ENV_REGEX_NS}/Robot/pelvis"
    scanner.offset.pos = (0.0, 0.0, 20.0)
    scanner.debug_vis = False
    cfg.observations.policy.height_scan = None
    cfg.observations.critic.height_scan = None

    # Keep the walking references used for flat training and exclude the rough task's stair clips.
    dataset = cfg.motion_data.motion_dataset
    dataset.motion_data_weights = {
        name: weight for name, weight in dataset.motion_data_weights.items() if name.startswith("walk_and_run/")
    }
    cfg.scene.foot_volume_points = None
    cfg.scene.knee_volume_points = None
    cfg.events.register_virtual_obstacles = None
    cfg.rewards.volume_points_penetration_feet = None
    cfg.rewards.volume_points_penetration_knee = None
    cfg.curriculum.volume_points_penetration_feet_weight = None
    cfg.curriculum.volume_points_penetration_knee_weight = None

    cfg.rewards.track_lin_vel_xy_exp.weight = 1.5
    cfg.rewards.track_ang_vel_z_exp.weight = 1.0
    cfg.rewards.lin_vel_z_l2.weight = -0.2
    # Allow lateral weight transfer and hip rotation while walking.
    cfg.rewards.joint_deviation_hip.func = mdp.stand_still_joint_deviation_l1
    cfg.rewards.joint_deviation_hip.params["command_name"] = "base_velocity"
    cfg.rewards.flat_orientation_l2.weight = -1.0
    cfg.rewards.base_height.weight = -3.0
    # This inherited term targets torso_link. Keep only the IMU bonus for the torso.
    cfg.rewards.pelvis_orientation_l2 = None
    cfg.rewards.torso_imu_upright = RewTerm(
        func=mdp.torso_imu_upright,
        weight=0.1,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link"), "std": math.radians(6.0)},
    )
    # Cover all physics steps between actions. A single touchdown must not hide a short hop.
    cfg.scene.contact_forces.history_length = cfg.decimation
    cfg.rewards.fly.func = mdp.airborne_fraction
    cfg.rewards.fly.weight = -2.0
    feet = {
        "command_name": "base_velocity",
        "sensor_cfg": SceneEntityCfg(
            "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        ),
    }
    cfg.rewards.feet_air_time = RewTerm(
        func=mdp.walking_single_support, weight=1.5, params={**copy.deepcopy(feet), "threshold": 0.4}
    )
    cfg.rewards.single_support = RewTerm(func=mdp.walking_support_bonus, weight=0.5, params=copy.deepcopy(feet))
    cfg.rewards.feet_alternation = RewTerm(func=mdp.walking_alternation, weight=1.0, params=copy.deepcopy(feet))
    cfg.rewards.feet_clearance = RewTerm(
        func=mdp.walking_clearance,
        weight=0.5,
        params={
            **feet,
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
        },
    )
    cfg.rewards.joint_deviation_ankles = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.2,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.08,
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"]),
        },
    )


@configclass
class G1AmpFlatEnvCfg(G1AmpRoughEnvCfg):
    """Blind walking on mostly flat ground with gentle slopes and low uneven terrain."""

    def __post_init__(self):
        super().__post_init__()
        _configure_flat(self)
        self.commands.base_velocity.forward_stop_probability = 0.35
        self.commands.base_velocity.forward_stop_start_iteration = 3000
        settling_speed = 0.20
        self.rewards.stand_still.params["flat_settling_speed"] = settling_speed
        self.rewards.settled_ankle_pitch = RewTerm(
            func=mdp.settled_joint_vel_l2,
            weight=-0.06,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_ankle_pitch_joint"),
                "flat_settling_speed": settling_speed,
            },
        )


@configclass
class G1AmpFlatEnvCfg_PLAY(G1AmpRoughEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _configure_flat(self)
