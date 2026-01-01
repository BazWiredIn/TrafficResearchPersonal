"""Metrics collection and visualization for ring road simulation.

Provides:
- StepMetrics: Per-timestep metric storage
- MetricsCollector: Collects TTC, gap, speed variance, jerk over time
- Plotting functions for trace plots and space-time heatmaps
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional

import numpy as np


@dataclass
class StepMetrics:
    """Metrics for a single simulation timestep."""

    time: float                    # simulation time (s)
    speeds: np.ndarray             # speed per vehicle (m/s)
    gaps: np.ndarray               # gap per vehicle (m)
    accels: np.ndarray             # acceleration per vehicle (m/s^2)
    ttcs: np.ndarray               # time-to-collision per vehicle (s)
    jerks: np.ndarray              # jerk per vehicle (m/s^3)

    # Aggregates
    speed_mean: float              # mean speed across fleet
    speed_var: float               # speed variance (wave indicator)
    min_gap: float                 # minimum gap in fleet
    min_ttc: float                 # minimum TTC in fleet
    mean_abs_jerk: float           # mean |jerk| (comfort metric)

    # Per-vehicle data for heatmaps
    vehicle_ids: List[str] = field(default_factory=list)


class MetricsCollector:
    """Collects and aggregates metrics across simulation steps."""

    def __init__(self, config):
        """Initialize collector with simulation config."""
        self.config = config
        self.history: List[StepMetrics] = []

        # Track previous accelerations for jerk calculation
        self.prev_accels: Dict[str, float] = {}

        # Track vehicle order for consistent heatmap indexing
        self.vehicle_index: Dict[str, int] = {}

    def compute_step(
        self, vehicle_states: Dict[str, Dict[str, Any]], time: float
    ) -> StepMetrics:
        """Compute metrics for current step.

        Args:
            vehicle_states: Dict mapping vehicle_id to state dict with keys:
                - speed: current speed (m/s)
                - gap: gap to leader (m)
                - lead_speed: leader speed (m/s)
                - accel: applied acceleration (m/s^2)
            time: current simulation time (s)

        Returns:
            StepMetrics for this timestep
        """
        vehicle_ids = sorted(vehicle_states.keys())

        # Build vehicle index on first step
        if not self.vehicle_index:
            for i, vid in enumerate(vehicle_ids):
                self.vehicle_index[vid] = i

        speeds = []
        gaps = []
        accels = []
        ttcs = []
        jerks = []

        for vid in vehicle_ids:
            state = vehicle_states[vid]
            speed = state['speed']
            gap = state['gap']
            lead_speed = state['lead_speed']
            accel = state.get('accel', 0.0)

            speeds.append(speed)
            gaps.append(gap)
            accels.append(accel)

            # TTC: gap / relative_speed (when approaching)
            v_rel = speed - lead_speed
            if v_rel > self.config.ttc_epsilon:
                ttc = gap / v_rel
            else:
                ttc = float('inf')  # not approaching
            ttcs.append(min(ttc, self.config.ttc_max))

            # Jerk: d(accel)/dt
            if vid in self.prev_accels:
                jerk = (accel - self.prev_accels[vid]) / self.config.dt
            else:
                jerk = 0.0
            jerks.append(jerk)
            self.prev_accels[vid] = accel

        # Convert to numpy arrays
        speeds = np.array(speeds)
        gaps = np.array(gaps)
        accels = np.array(accels)
        ttcs = np.array(ttcs)
        jerks = np.array(jerks)

        # Compute aggregates
        step = StepMetrics(
            time=time,
            speeds=speeds,
            gaps=gaps,
            accels=accels,
            ttcs=ttcs,
            jerks=jerks,
            speed_mean=float(np.mean(speeds)),
            speed_var=float(np.var(speeds)),
            min_gap=float(np.min(gaps)) if len(gaps) > 0 else 0.0,
            min_ttc=float(np.min(ttcs)) if len(ttcs) > 0 else float('inf'),
            mean_abs_jerk=float(np.mean(np.abs(jerks))) if len(jerks) > 0 else 0.0,
            vehicle_ids=vehicle_ids,
        )

        self.history.append(step)
        return step

    def finalize(self) -> Dict[str, Any]:
        """Compute episode-level aggregated metrics.

        Returns:
            Dict with episode summary statistics
        """
        if not self.history:
            return {"error": "No data collected"}

        # Time series of key metrics
        speed_means = [s.speed_mean for s in self.history]
        speed_vars = [s.speed_var for s in self.history]
        min_gaps = [s.min_gap for s in self.history]
        min_ttcs = [s.min_ttc for s in self.history]
        mean_jerks = [s.mean_abs_jerk for s in self.history]

        return {
            # Speed statistics
            "avg_speed": float(np.mean(speed_means)),
            "std_speed": float(np.std(speed_means)),

            # Wave indicator (high variance = stop-and-go)
            "avg_speed_variance": float(np.mean(speed_vars)),
            "max_speed_variance": float(np.max(speed_vars)),

            # Safety metrics
            "min_gap_ever": float(np.min(min_gaps)),
            "avg_min_gap": float(np.mean(min_gaps)),
            "min_ttc_ever": float(np.min(min_ttcs)),
            "ttc_below_2s_fraction": float(np.mean([1 if t < 2.0 else 0 for t in min_ttcs])),

            # Comfort metrics
            "avg_abs_jerk": float(np.mean(mean_jerks)),
            "max_abs_jerk": float(np.max(mean_jerks)),

            # Episode info
            "num_steps": len(self.history),
            "duration": self.history[-1].time if self.history else 0.0,
        }

    def plot_episode(self, save_path: Optional[str] = None) -> None:
        """Generate 4-panel episode trace plot.

        Panels:
        1. Speed variance over time (wave indicator)
        2. Minimum gap over time (safety)
        3. Minimum TTC over time (safety)
        4. Mean speed over time (throughput)

        Args:
            save_path: If provided, save figure to this path. Otherwise show.
        """
        import matplotlib.pyplot as plt

        if not self.history:
            print("No data to plot")
            return

        times = [s.time for s in self.history]

        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        fig.suptitle("Ring Road Simulation - Episode Traces", fontsize=14)

        # 1. Speed variance over time (wave indicator)
        speed_vars = [s.speed_var for s in self.history]
        axes[0].plot(times, speed_vars, 'b-', linewidth=0.8)
        axes[0].set_ylabel('Speed Variance\n(m/s)²')
        axes[0].set_title('Stop-and-Go Wave Indicator (high variance = waves)')
        axes[0].grid(True, alpha=0.3)

        # 2. Minimum gap over time
        min_gaps = [s.min_gap for s in self.history]
        axes[1].plot(times, min_gaps, 'r-', linewidth=0.8)
        axes[1].axhline(y=self.config.s0, color='k', linestyle='--',
                        label=f's0 = {self.config.s0}m')
        axes[1].set_ylabel('Min Gap (m)')
        axes[1].set_title('Minimum Gap in Fleet')
        axes[1].legend(loc='upper right')
        axes[1].grid(True, alpha=0.3)

        # 3. Minimum TTC over time
        min_ttcs = [min(s.min_ttc, 20.0) for s in self.history]  # cap for display
        axes[2].plot(times, min_ttcs, 'g-', linewidth=0.8)
        axes[2].axhline(y=2.0, color='k', linestyle='--', label='Critical TTC = 2s')
        axes[2].set_ylabel('Min TTC (s)')
        axes[2].set_title('Minimum Time-to-Collision in Fleet')
        axes[2].legend(loc='upper right')
        axes[2].grid(True, alpha=0.3)
        axes[2].set_ylim(bottom=0)

        # 4. Mean speed over time
        speed_means = [s.speed_mean for s in self.history]
        axes[3].plot(times, speed_means, 'purple', linewidth=0.8)
        axes[3].set_ylabel('Mean Speed (m/s)')
        axes[3].set_xlabel('Time (s)')
        axes[3].set_title('Fleet Average Speed (throughput)')
        axes[3].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved trace plot to {save_path}")
        else:
            plt.show()

        plt.close()


def plot_speed_heatmap(
    history: List[StepMetrics],
    save_path: Optional[str] = None
) -> None:
    """Generate space-time diagram showing wave propagation.

    X-axis: time
    Y-axis: vehicle index (position on ring)
    Color: speed

    Args:
        history: List of StepMetrics from simulation
        save_path: If provided, save figure. Otherwise show.
    """
    import matplotlib.pyplot as plt

    if not history:
        print("No data to plot")
        return

    # Find maximum number of vehicles across all steps
    max_vehicles = max(len(step.speeds) for step in history)
    num_steps = len(history)

    if max_vehicles == 0:
        print("No vehicle data to plot")
        return

    # Create 2D array: rows = vehicles, cols = time
    # Use NaN for missing vehicles
    speeds_matrix = np.full((max_vehicles, num_steps), np.nan)
    for t, step in enumerate(history):
        n = len(step.speeds)
        if n > 0:
            speeds_matrix[:n, t] = step.speeds

    times = [s.time for s in history]

    fig, ax = plt.subplots(figsize=(14, 6))

    # Use masked array to handle NaN values
    masked_speeds = np.ma.masked_invalid(speeds_matrix)

    im = ax.imshow(
        masked_speeds,
        aspect='auto',
        cmap='RdYlGn',
        origin='lower',
        extent=[times[0], times[-1], 0, max_vehicles],
        interpolation='nearest',
    )

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Vehicle Index (position on ring)')
    ax.set_title('Space-Time Diagram: Speed Heatmap\n(diagonal patterns indicate propagating waves)')

    cbar = plt.colorbar(im, ax=ax, label='Speed (m/s)')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved heatmap to {save_path}")
    else:
        plt.show()

    plt.close()


def plot_ttc_distribution(
    history: List[StepMetrics],
    save_path: Optional[str] = None
) -> None:
    """Plot histogram of TTC values across entire episode.

    Args:
        history: List of StepMetrics from simulation
        save_path: If provided, save figure. Otherwise show.
    """
    import matplotlib.pyplot as plt

    if not history:
        print("No data to plot")
        return

    # Collect all TTC values (exclude inf)
    all_ttcs = []
    for step in history:
        for ttc in step.ttcs:
            if ttc < 100.0:  # exclude very high/inf values
                all_ttcs.append(ttc)

    if not all_ttcs:
        print("No finite TTC values to plot")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(all_ttcs, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(x=2.0, color='r', linestyle='--', linewidth=2,
               label='Critical TTC = 2s')
    ax.set_xlabel('Time-to-Collision (s)')
    ax.set_ylabel('Frequency')
    ax.set_title('TTC Distribution Across Episode')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add statistics
    ttcs_array = np.array(all_ttcs)
    stats_text = (
        f"Mean: {np.mean(ttcs_array):.2f}s\n"
        f"Min: {np.min(ttcs_array):.2f}s\n"
        f"5th percentile: {np.percentile(ttcs_array, 5):.2f}s\n"
        f"< 2s: {100 * np.mean(ttcs_array < 2.0):.1f}%"
    )
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved TTC distribution to {save_path}")
    else:
        plt.show()

    plt.close()
