"""Configuration for ring road traffic benchmark.

Single source of truth for all simulation parameters.
Based on Wu et al. (2017) ring road experiments: 230m circumference, 22 vehicles.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RingConfig:
    """Configuration for ring road simulation.

    Default values are set to the classic Wu et al. experimental setup
    which is known to produce stop-and-go waves at this density.
    """

    # === Ring Geometry ===
    circumference: float = 300.0      # meters
    num_vehicles: int = 22            # vehicles (critical density for waves)

    # === Vehicle Parameters (human-scale) ===
    vehicle_length: float = 5.0       # meters
    max_speed: float = 30.0           # m/s (~67 mph)

    # === Simulation Timing ===
    dt: float = 0.1                   # seconds (SUMO step length)
    duration: float = 300.0           # seconds (5 min episodes)
    reaction_delay_steps: int = 3     # steps (~0.3s reaction time)

    # === IDM Base Parameters ===
    # Typical human-scale values from literature
    v0: float = 25.0                  # desired velocity (m/s)
    T: float = 1.5                    # safe time headway (s)
    s0: float = 2.0                   # minimum gap (m)
    a: float = 1.5                    # max acceleration (m/s^2)
    b: float = 2.0                    # comfortable deceleration (m/s^2)
    delta: int = 4                    # acceleration exponent

    # === IDM Heterogeneity (std dev for per-driver sampling) ===
    v0_std: float = 3.0               # desired velocity variance
    T_std: float = 0.3                # time headway variance
    a_std: float = 0.3                # acceleration variance
    b_std: float = 0.3                # deceleration variance

    # === OU Process for v0(t) Temporal Variability ===
    ou_theta: float = 0.1             # mean reversion rate (1/s)
    ou_sigma: float = 0.02            # volatility (fraction of v0)
    ou_mu: float = 1.0                # mean (multiplier, centered at 1.0)

    # === SUMO Configuration ===
    sumo_binary: str = "sumo"         # "sumo" or "sumo-gui"
    seed: int = 42                    # random seed for reproducibility

    # === Metrics ===
    ttc_epsilon: float = 0.01         # avoid division by zero in TTC calc
    ttc_max: float = 100.0            # cap TTC for numerical stability

    # === Derived Properties ===
    @property
    def initial_spacing(self) -> float:
        """Uniform spacing for vehicle initialization (m)."""
        return self.circumference / self.num_vehicles

    @property
    def initial_gap(self) -> float:
        """Initial gap between vehicles (m)."""
        return self.initial_spacing - self.vehicle_length

    @property
    def max_steps(self) -> int:
        """Maximum simulation steps for one episode."""
        return int(self.duration / self.dt)

    @property
    def reaction_delay_seconds(self) -> float:
        """Reaction delay in seconds."""
        return self.reaction_delay_steps * self.dt


def get_config(**overrides) -> RingConfig:
    """Create a RingConfig with optional parameter overrides.

    Example:
        config = get_config(num_vehicles=30, duration=600)
    """
    return RingConfig(**overrides)
