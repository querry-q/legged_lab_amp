from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from .velocity_command import AmpVelocityCommand


@configclass
class AmpVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`AmpVelocityCommand`.

    Kept free of any import that pulls ``isaaclab.markers`` / pxr, so this module is safe to
    import at package load time (before ``SimulationApp`` starts). The command term is
    referenced by a string ``class_type`` path and only imported at runtime (after the app is
    up), mirroring the stock ``UniformVelocityCommandCfg``.
    """

    class_type: type[AmpVelocityCommand] | str = "{DIR}.velocity_command:AmpVelocityCommand"

    animation: str = "animation"
    """Name of the animation term to read the reference-motion frame from on reset."""

    reset_heading_lookahead: float = 0.5
    """Look-ahead time tau (s) used on reset: heading_target = wrap_to_pi(heading_w + ang_vel_z * tau)."""

    reset_standing_from_default: bool = False
    """If True, reset standing-command envs to the robot default state instead of a reference walking frame."""

    forward_stop_probability: float = 0.0
    """Fraction of flat-tile resets used for a standing start, forward walk and stop."""

    forward_stop_start_iteration: int = 0
    """Enable the sequence on new resets after this many complete training rollouts."""

    steps_per_iteration: int = 24
    """Overridden by the training runner's actual rollout length."""

    forward_stop_speed_range: tuple[float, float] = (0.55, 0.9)
    forward_stop_walk_time_range: tuple[float, float] = (1.8, 3.0)
    forward_stop_hold_time_range: tuple[float, float] = (1.5, 2.5)
