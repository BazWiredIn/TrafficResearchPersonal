"""Ring road traffic simulation using SUMO + TraCI.

This module provides:
- Driver: IDM controller with heterogeneous parameters, OU temporal variation, and reaction delay
- RingRoadSim: SUMO interface for ring road simulation with metric collection
"""

import os
import sys
import tempfile
import argparse
import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import numpy as np

# SUMO imports - TraCI for network control
if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import traci

from config import RingConfig, get_config
from metrics import MetricsCollector, plot_speed_heatmap


class Driver:
    """Human driver with heterogeneous IDM parameters and temporal variability.

    Features:
    - Heterogeneous IDM: Parameters sampled from Gaussians at initialization
    - OU Process: Desired speed v0(t) varies over time via Ornstein-Uhlenbeck
    - Reaction Delay: Perceives lead vehicle state with configurable delay
    """

    def __init__(self, vehicle_id: str, config: RingConfig, rng: np.random.Generator):
        self.vehicle_id = vehicle_id
        self.config = config
        self.rng = rng

        # Sample heterogeneous IDM parameters (fixed per driver)
        self.v0_base = max(10.0, rng.normal(config.v0, config.v0_std))
        self.T = np.clip(rng.normal(config.T, config.T_std), 0.5, 3.0)
        self.a = np.clip(rng.normal(config.a, config.a_std), 0.5, 3.0)
        self.b = np.clip(rng.normal(config.b, config.b_std), 0.5, 4.0)

        # OU process state for temporal v0 variation (starts at mean)
        self.ou_state = 1.0

        # Reaction delay buffer (stores (gap, lead_speed) tuples)
        buffer_size = config.reaction_delay_steps + 1
        self.perception_buffer: deque = deque(maxlen=buffer_size)

        # Track previous acceleration for jerk calculation
        self.prev_accel: float = 0.0

    def update_ou(self, dt: float) -> None:
        """Update Ornstein-Uhlenbeck process for desired speed variation.

        dx = theta * (mu - x) * dt + sigma * sqrt(dt) * N(0,1)
        """
        theta = self.config.ou_theta
        sigma = self.config.ou_sigma
        mu = self.config.ou_mu

        noise = self.rng.normal()
        dx = theta * (mu - self.ou_state) * dt + sigma * math.sqrt(dt) * noise
        self.ou_state = np.clip(self.ou_state + dx, 0.8, 1.2)

    @property
    def v0(self) -> float:
        """Current desired speed with OU modulation."""
        return self.v0_base * self.ou_state

    def record_perception(self, gap: float, lead_speed: float) -> None:
        """Store current perception for delayed use."""
        self.perception_buffer.append((gap, lead_speed))

    def get_delayed_perception(self) -> Tuple[float, float]:
        """Return gap and lead_speed from reaction_delay steps ago."""
        delay = self.config.reaction_delay_steps
        if len(self.perception_buffer) > delay:
            return self.perception_buffer[0]  # oldest observation
        elif len(self.perception_buffer) > 0:
            return self.perception_buffer[0]  # use oldest available
        else:
            # Default safe values before buffer fills
            return (self.config.initial_gap, self.v0)

    def compute_idm_accel(self, speed: float, gap: float, lead_speed: float) -> float:
        """Compute IDM acceleration.

        a = a_max * [1 - (v/v0)^delta - (s*/gap)^2]
        where s* = s0 + v*T + v*dv / (2*sqrt(a*b))
        """
        v0 = self.v0  # includes OU modulation
        T = self.T
        s0 = self.config.s0
        a = self.a
        b = self.b
        delta = self.config.delta

        # Relative velocity (positive when approaching)
        dv = speed - lead_speed

        # Desired gap s*
        interaction_term = speed * dv / (2 * math.sqrt(a * b))
        s_star = s0 + max(0.0, speed * T + interaction_term)

        # IDM acceleration
        if gap > 0.01:  # avoid division by zero
            free_road_term = (speed / v0) ** delta if v0 > 0 else 0
            interaction_ratio = (s_star / gap) ** 2
            accel = a * (1 - free_road_term - interaction_ratio)
        else:
            accel = -b  # emergency brake

        # Clip to physical limits
        accel = float(np.clip(accel, -self.config.b * 2, self.config.a))

        # Store for jerk calculation
        self.prev_accel = accel

        return accel


class RingRoadSim:
    """Ring road traffic simulation using SUMO.

    Manages SUMO network generation, vehicle control via TraCI,
    and metric collection.
    """

    def __init__(self, config: RingConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.drivers: Dict[str, Driver] = {}
        self.step_count = 0

        # SUMO temporary files
        self.temp_dir: Optional[str] = None
        self.net_file: Optional[str] = None
        self.rou_file: Optional[str] = None

        # Metrics collector
        self.metrics = MetricsCollector(config)

        # Track vehicle order for ring wrap-around
        self.vehicle_order: List[str] = []

    def _generate_ring_network(self) -> str:
        """Generate SUMO network for circular ring road.

        Creates a polygon with many segments to approximate a circle.
        Uses 32 segments for a smooth ring.
        Returns path to generated .net.xml file.
        """
        self.temp_dir = tempfile.mkdtemp(prefix="ring_road_")

        # Use 32 segments for a smooth approximation of a circle
        self.num_edges = 32
        radius = self.config.circumference / (2 * math.pi)
        angle_step = 2 * math.pi / self.num_edges

        # Generate node positions on a circle
        nodes_xml = ['<?xml version="1.0" encoding="UTF-8"?>']
        nodes_xml.append('<nodes>')
        for i in range(self.num_edges):
            angle = i * angle_step
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            nodes_xml.append(f'    <node id="n{i}" x="{x:.4f}" y="{y:.4f}" type="priority"/>')
        nodes_xml.append('</nodes>')

        nodes_file = os.path.join(self.temp_dir, "ring.nod.xml")
        with open(nodes_file, "w") as f:
            f.write("\n".join(nodes_xml))

        # Generate edges connecting nodes in a ring
        edges_xml = ['<?xml version="1.0" encoding="UTF-8"?>']
        edges_xml.append('<edges>')
        for i in range(self.num_edges):
            next_i = (i + 1) % self.num_edges
            edges_xml.append(
                f'    <edge id="e{i}" from="n{i}" to="n{next_i}" '
                f'numLanes="1" speed="{self.config.max_speed}" priority="1"/>'
            )
        edges_xml.append('</edges>')

        edges_file = os.path.join(self.temp_dir, "ring.edg.xml")
        with open(edges_file, "w") as f:
            f.write("\n".join(edges_xml))

        # Generate network using netconvert
        self.net_file = os.path.join(self.temp_dir, "ring.net.xml")
        import subprocess
        netconvert_cmd = [
            "netconvert",
            "--node-files", nodes_file,
            "--edge-files", edges_file,
            "--output-file", self.net_file,
            "--no-turnarounds",
            "--no-internal-links",
        ]

        result = subprocess.run(netconvert_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"netconvert failed: {result.stderr}")

        return self.net_file

    def _generate_routes(self) -> str:
        """Generate route file with uniform vehicle placement.

        Returns path to generated .rou.xml file.
        """
        num_edges = self.num_edges  # Use the same number as network generation
        edge_ids = [f"e{i}" for i in range(num_edges)]
        route_edges = " ".join(edge_ids)

        # Calculate positions for uniform vehicle distribution
        num_vehicles = self.config.num_vehicles
        spacing = self.config.initial_spacing
        edge_length = self.config.circumference / num_edges

        routes_xml = ['<?xml version="1.0" encoding="UTF-8"?>']
        routes_xml.append('<routes>')

        # Vehicle type - we control behavior via TraCI, so use simple type
        routes_xml.append(
            f'    <vType id="human" length="{self.config.vehicle_length}" '
            f'maxSpeed="{self.config.max_speed}" accel="3.0" decel="4.5" '
            f'sigma="0" tau="0.5" color="yellow"/>'
        )

        # Route definition (circular, repeats forever)
        routes_xml.append(f'    <route id="ring" edges="{route_edges}" repeat="10000"/>')

        # Place vehicles uniformly around the ring
        # Each vehicle needs its own route starting from its departure edge
        for i in range(num_vehicles):
            position_on_ring = i * spacing
            # Find which edge and position within edge
            edge_index = int(position_on_ring / edge_length) % num_edges
            pos_in_edge = position_on_ring % edge_length
            # Ensure position is valid (leave room for vehicle length)
            pos_in_edge = min(pos_in_edge, edge_length - self.config.vehicle_length - 0.5)
            pos_in_edge = max(0.1, pos_in_edge)

            vid = f"v{i}"

            # Create a route starting from this vehicle's edge
            # Route goes: edge_index -> edge_index+1 -> ... (long enough for the episode)
            vehicle_route_edges = []
            for j in range(num_edges * 50):  # Long route for continuous driving
                vehicle_route_edges.append(f"e{(edge_index + j) % num_edges}")
            vehicle_route = " ".join(vehicle_route_edges)

            routes_xml.append(f'    <route id="route_{vid}" edges="{vehicle_route}"/>')
            routes_xml.append(
                f'    <vehicle id="{vid}" type="human" route="route_{vid}" '
                f'depart="0" departPos="{pos_in_edge:.2f}" departSpeed="0" '
                f'departLane="free"/>'
            )
            self.vehicle_order.append(vid)

        routes_xml.append('</routes>')

        self.rou_file = os.path.join(self.temp_dir, "ring.rou.xml")
        with open(self.rou_file, "w") as f:
            f.write("\n".join(routes_xml))

        return self.rou_file

    def _get_vehicle_position_on_ring(self, vid: str) -> float:
        """Get vehicle's position along the ring (0 to circumference)."""
        edge_id = traci.vehicle.getRoadID(vid)
        if not edge_id.startswith("e"):
            # Vehicle might be on internal edge during lane change
            # Use last known position or estimate
            return 0.0

        edge_index = int(edge_id[1:])
        edge_length = self.config.circumference / self.num_edges
        pos_in_edge = traci.vehicle.getLanePosition(vid)

        return edge_index * edge_length + pos_in_edge

    def _get_ring_leader(self, vid: str) -> Tuple[float, float, str]:
        """Find leader vehicle on the ring, handling wrap-around.

        Returns: (gap, lead_speed, lead_id)
        """
        my_pos = self._get_vehicle_position_on_ring(vid)
        my_speed = traci.vehicle.getSpeed(vid)
        circumference = self.config.circumference

        min_gap = float('inf')
        leader_speed = my_speed
        leader_id = ""

        for other_vid in traci.vehicle.getIDList():
            if other_vid == vid:
                continue

            other_pos = self._get_vehicle_position_on_ring(other_vid)

            # Distance ahead on ring (positive = ahead)
            dist = other_pos - my_pos
            if dist < 0:
                dist += circumference  # wrap around

            # Subtract vehicle lengths for gap
            gap = dist - self.config.vehicle_length

            if 0 < gap < min_gap:
                min_gap = gap
                leader_speed = traci.vehicle.getSpeed(other_vid)
                leader_id = other_vid

        if min_gap == float('inf'):
            # No other vehicles, use large gap
            min_gap = circumference / 2

        return min_gap, leader_speed, leader_id

    def start(self) -> None:
        """Start SUMO simulation and initialize drivers."""
        # Generate network and routes
        self._generate_ring_network()
        self._generate_routes()

        # Build SUMO command
        sumo_cmd = [
            self.config.sumo_binary,
            "-n", self.net_file,
            "-r", self.rou_file,
            "--step-length", str(self.config.dt),
            "--no-warnings", "true",
            "--seed", str(self.config.seed),
            "--collision.action", "warn",
            "--time-to-teleport", "-1",  # disable teleporting
        ]

        traci.start(sumo_cmd)

        # Step once to load vehicles
        traci.simulationStep()

        # Create Driver objects for each vehicle
        for vid in traci.vehicle.getIDList():
            self.drivers[vid] = Driver(vid, self.config, self.rng)

        self.step_count = 0

    def step(self) -> Dict[str, Any]:
        """Execute one simulation step.

        1. Collect current state from SUMO
        2. Record perceptions (for delayed reaction)
        3. Compute IDM accelerations with delayed perception
        4. Apply speed commands to SUMO
        5. Advance SUMO simulation
        6. Compute and return metrics

        Returns: Dict with current step metrics
        """
        dt = self.config.dt
        vehicle_states: Dict[str, Dict[str, Any]] = {}

        # 1. Collect current state from SUMO and record perceptions
        vehicle_ids = list(traci.vehicle.getIDList())
        for vid in vehicle_ids:
            if vid not in self.drivers:
                # Vehicle spawned mid-simulation, create driver
                self.drivers[vid] = Driver(vid, self.config, self.rng)

            speed = traci.vehicle.getSpeed(vid)
            gap, lead_speed, lead_id = self._get_ring_leader(vid)

            vehicle_states[vid] = {
                'speed': speed,
                'gap': gap,
                'lead_speed': lead_speed,
                'lead_id': lead_id,
            }

            # Record perception for delayed reaction
            self.drivers[vid].record_perception(gap, lead_speed)

        # 2. Compute IDM accelerations with delayed perception
        for vid, driver in self.drivers.items():
            if vid not in vehicle_states:
                continue

            speed = vehicle_states[vid]['speed']

            # Get delayed perception
            delayed_gap, delayed_lead_speed = driver.get_delayed_perception()

            # Update OU process for v0 variation
            driver.update_ou(dt)

            # Compute IDM acceleration
            accel = driver.compute_idm_accel(speed, delayed_gap, delayed_lead_speed)

            # Compute target speed
            target_speed = speed + accel * dt
            target_speed = np.clip(target_speed, 0.0, self.config.max_speed)

            # Apply to SUMO
            traci.vehicle.setSpeed(vid, float(target_speed))

            # Store for metrics
            vehicle_states[vid]['accel'] = accel
            vehicle_states[vid]['target_speed'] = target_speed

        # 3. Advance SUMO
        traci.simulationStep()
        self.step_count += 1

        # 4. Compute and log metrics
        step_metrics = self.metrics.compute_step(vehicle_states, self.step_count * dt)

        return step_metrics

    def run_episode(self) -> Dict[str, Any]:
        """Run full episode, return aggregated metrics."""
        self.start()

        max_steps = self.config.max_steps

        try:
            for step_num in range(max_steps):
                self.step()

                # Optional: print progress
                if (step_num + 1) % 100 == 0:
                    print(f"Step {step_num + 1}/{max_steps}")

        except traci.exceptions.FatalTraCIError as e:
            print(f"SUMO error at step {self.step_count}: {e}")

        episode_metrics = self.metrics.finalize()
        self.close()

        return episode_metrics

    def close(self) -> None:
        """Clean up SUMO connection and temporary files."""
        try:
            traci.close()
        except:
            pass

        # Optionally clean up temp files
        # import shutil
        # if self.temp_dir and os.path.exists(self.temp_dir):
        #     shutil.rmtree(self.temp_dir)


def main():
    """CLI interface for running ring road simulation."""
    parser = argparse.ArgumentParser(
        description="Ring road traffic simulation for wave analysis"
    )
    parser.add_argument("--cars", type=int, default=22,
                        help="Number of vehicles (default: 22)")
    parser.add_argument("--length", type=float, default=300.0,
                        help="Ring circumference in meters (default: 300)")
    parser.add_argument("--duration", type=float, default=300.0,
                        help="Episode duration in seconds (default: 300)")
    parser.add_argument("--dt", type=float, default=0.1,
                        help="Simulation timestep in seconds (default: 0.1)")
    parser.add_argument("--reaction", type=int, default=3,
                        help="Reaction delay in steps (default: 3)")
    parser.add_argument("--ou-sigma", type=float, default=0.02,
                        help="OU process volatility (default: 0.02)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--gui", action="store_true",
                        help="Use SUMO GUI for visualization")
    parser.add_argument("--plot", type=str, default=None,
                        help="Save trace plots to this path prefix")

    args = parser.parse_args()

    # Build config from CLI args
    config = get_config(
        num_vehicles=args.cars,
        circumference=args.length,
        duration=args.duration,
        dt=args.dt,
        reaction_delay_steps=args.reaction,
        ou_sigma=args.ou_sigma,
        seed=args.seed,
        sumo_binary="sumo-gui" if args.gui else "sumo",
    )

    print("=" * 60)
    print("Ring Road Traffic Benchmark")
    print("=" * 60)
    print(f"Vehicles: {config.num_vehicles}")
    print(f"Circumference: {config.circumference}m")
    print(f"Initial spacing: {config.initial_spacing:.2f}m")
    print(f"Initial gap: {config.initial_gap:.2f}m")
    print(f"Duration: {config.duration}s ({config.max_steps} steps)")
    print(f"Reaction delay: {config.reaction_delay_seconds:.2f}s")
    print(f"Seed: {config.seed}")
    print("=" * 60)

    # Run simulation
    sim = RingRoadSim(config)
    episode_metrics = sim.run_episode()

    # Print results
    print("\n" + "=" * 60)
    print("Episode Results")
    print("=" * 60)
    for key, value in episode_metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # Generate plots if requested
    if args.plot:
        print(f"\nSaving plots to {args.plot}_*.png")
        sim.metrics.plot_episode(f"{args.plot}_traces.png")
        plot_speed_heatmap(sim.metrics.history, f"{args.plot}_heatmap.png")
        print("Done!")
    else:
        # Show plots interactively
        print("\nGenerating plots...")
        sim.metrics.plot_episode()
        plot_speed_heatmap(sim.metrics.history)


if __name__ == "__main__":
    main()
