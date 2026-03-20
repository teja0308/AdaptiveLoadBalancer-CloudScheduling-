"""
simulator.py — Workload trace generator and VM monitoring simulator.

Generates synthetic cloud workload traces that mimic real patterns
(Bitbrains-style) with:
  - Daily sinusoidal cycles (peak during business hours)
  - Random spikes (sudden load bursts)
  - Gradual trends (slow drift up or down)
  - Gaussian noise
  - Network delays (inter-VM latency)
  - Bandwidth constraints

Also provides a monitoring loop that feeds VM utilisation history buffers.
"""

from __future__ import annotations

import numpy as np
from collections import deque
from typing import Optional

from models import VM, Task, create_heterogeneous_vms, create_random_tasks


# ======================================================================
# Synthetic Trace Generation
# ======================================================================

def generate_synthetic_trace(
    n_steps: int = 8640,
    interval_seconds: float = 10.0,
    seed: int = 0,
    base_util: float = 0.30,
    daily_amplitude: float = 0.20,
    spike_prob: float = 0.005,
    spike_magnitude: float = 0.30,
    trend_slope: float = 0.0,
    noise_std: float = 0.03,
) -> np.ndarray:
    """Generate a single synthetic utilisation time-series.

    The trace models a 24-hour workload pattern repeated over the total
    simulation window. One step = *interval_seconds* (default 10 s),
    so 8640 steps ≈ 24 hours.

    Parameters
    ----------
    n_steps : int
        Number of time steps to generate.
    interval_seconds : float
        Seconds per time step.
    seed : int
        RNG seed for reproducibility.
    base_util : float
        Baseline utilisation (mean level).
    daily_amplitude : float
        Amplitude of the daily sinusoidal cycle.
    spike_prob : float
        Per-step probability of a sudden spike.
    spike_magnitude : float
        Height of a spike (additive).
    trend_slope : float
        Linear trend per step (positive = gradual increase).
    noise_std : float
        Standard deviation of Gaussian noise.

    Returns
    -------
    np.ndarray
        Array of utilisation values clipped to [0, 1].
    """
    rng = np.random.RandomState(seed)
    t = np.arange(n_steps)

    # --- Daily sinusoidal cycle (peak around hour 14 = 2 PM) ---
    seconds_per_day = 86400.0
    steps_per_day = seconds_per_day / interval_seconds
    phase_shift = 14.0 / 24.0 * 2 * np.pi   # peak at 14:00
    daily = daily_amplitude * np.sin(2 * np.pi * t / steps_per_day - phase_shift)

    # --- Gradual linear trend ---
    trend = trend_slope * t

    # --- Random spikes ---
    spikes = np.zeros(n_steps)
    spike_mask = rng.rand(n_steps) < spike_prob
    spikes[spike_mask] = rng.uniform(0.5, 1.0, size=spike_mask.sum()) * spike_magnitude
    # Smooth spikes slightly (exponential decay over 5 steps)
    for i in range(1, n_steps):
        spikes[i] = max(spikes[i], spikes[i - 1] * 0.7)

    # --- Gaussian noise ---
    noise = rng.normal(0, noise_std, n_steps)

    trace = base_util + daily + trend + spikes + noise
    return np.clip(trace, 0.0, 1.0)


def generate_vm_traces(
    vms: list[VM],
    n_steps: int = 8640,
    interval_seconds: float = 10.0,
    seed: int = 42,
) -> dict[int, dict[str, np.ndarray]]:
    """Generate CPU and memory utilisation traces for every VM.

    Each VM gets a unique trace with slightly different parameters to
    simulate heterogeneous workload behaviour.

    Returns
    -------
    dict  { vm_id: {"cpu": np.ndarray, "mem": np.ndarray} }
    """
    rng = np.random.RandomState(seed)
    traces: dict[int, dict[str, np.ndarray]] = {}

    for vm in vms:
        vm_seed = seed + vm.vm_id * 7  # deterministic per-VM seed

        # Vary parameters slightly per VM
        base_cpu = rng.uniform(0.15, 0.45)
        base_mem = rng.uniform(0.20, 0.50)
        amp_cpu = rng.uniform(0.10, 0.30)
        amp_mem = rng.uniform(0.05, 0.20)
        trend_cpu = rng.uniform(-1e-5, 2e-5)
        trend_mem = rng.uniform(-1e-5, 1e-5)

        cpu_trace = generate_synthetic_trace(
            n_steps=n_steps,
            interval_seconds=interval_seconds,
            seed=vm_seed,
            base_util=base_cpu,
            daily_amplitude=amp_cpu,
            spike_prob=0.004,
            spike_magnitude=rng.uniform(0.15, 0.40),
            trend_slope=trend_cpu,
            noise_std=0.03,
        )

        mem_trace = generate_synthetic_trace(
            n_steps=n_steps,
            interval_seconds=interval_seconds,
            seed=vm_seed + 1000,
            base_util=base_mem,
            daily_amplitude=amp_mem,
            spike_prob=0.003,
            spike_magnitude=rng.uniform(0.10, 0.25),
            trend_slope=trend_mem,
            noise_std=0.02,
        )

        traces[vm.vm_id] = {"cpu": cpu_trace, "mem": mem_trace}

    return traces


# ======================================================================
# Network-aware simulation utilities
# ======================================================================

def compute_network_delay(
    task: Task,
    source_vm: VM,
    destination_vm: VM,
    rng: Optional[np.random.RandomState] = None,
) -> float:
    """Estimate network delay for task transmission between VMs.

    Models realistic network delay with:
      - Base latency between VMs (milliseconds)
      - Bandwidth constraint (data transfer time)
      - Jitter (random variance)

    Parameters
    ----------
    task : Task
        The task being transferred.
    source_vm : VM
        Source VM (often local/scheduler).
    destination_vm : VM
        Destination VM.
    rng : RandomState, optional
        RNG for jitter.

    Returns
    -------
    float
        Network delay in milliseconds.
    """
    if rng is None:
        rng = np.random.RandomState(42)

    # Base latency between VMs (in ms)
    base_latency = (source_vm.network_latency_ms + destination_vm.network_latency_ms) / 2.0

    # Estimate data size (rough heuristic: ~10 bytes per MI)
    estimated_data_mb = (task.length_mi * 10) / (1024 * 1024)
    
    # Use destination VM bandwidth (bottleneck)
    bw_mbps = destination_vm.bandwidth
    bw_mb_per_ms = bw_mbps / 1000.0  # convert to MB/ms

    # Transmission time
    transfer_time_ms = estimated_data_mb / max(bw_mb_per_ms, 0.01)

    # Add jitter (±5% of latency)
    jitter = rng.normal(0, base_latency * 0.05)

    total_delay_ms = base_latency + transfer_time_ms + jitter
    return max(0.1, total_delay_ms)  # ensure non-negative


def compute_bandwidth_constrained_exec_time(
    task: Task,
    vm: VM,
    network_delay_ms: float = 0.0,
) -> float:
    """Compute task execution time accounting for network latency.

    Parameters
    ----------
    task : Task
        The task.
    vm : VM
        The target VM.
    network_delay_ms : float
        Network transmission delay (ms).

    Returns
    -------
    float
        Total execution time in seconds (CPU exec + network delay).
    """
    # CPU execution time
    avail_mips = max(vm.available_cpu_mips, 100.0)  # avoid division by zero
    cpu_time_seconds = task.length_mi / avail_mips

    # Network delay contribution
    network_delay_seconds = network_delay_ms / 1000.0

    return cpu_time_seconds + network_delay_seconds


# ======================================================================
# Monitoring Simulator
# ======================================================================

class MonitoringSimulator:
    """Feeds pre-generated traces into VM objects step by step.

    Usage:
        monitor = MonitoringSimulator(vms, traces)
        for step in range(n_steps):
            monitor.tick(step)
            # VMs now have updated utilisation and history
    """

    def __init__(
        self,
        vms: list[VM],
        traces: dict[int, dict[str, np.ndarray]],
    ) -> None:
        self.vms = {vm.vm_id: vm for vm in vms}
        self.traces = traces
        self.current_step: int = 0

    def tick(self, step: Optional[int] = None) -> None:
        """Advance one monitoring interval and update all VM metrics.

        If *step* is None, auto-increments from the last step.
        """
        if step is not None:
            self.current_step = step
        else:
            self.current_step += 1

        for vm_id, vm in self.vms.items():
            trace = self.traces.get(vm_id)
            if trace is None:
                continue
            idx = self.current_step % len(trace["cpu"])
            vm.record_utilisation(
                cpu_util=float(trace["cpu"][idx]),
                mem_util=float(trace["mem"][idx]),
            )

    def tick_range(self, start: int, end: int) -> None:
        """Run ticks for a range of steps."""
        for s in range(start, end):
            self.tick(s)


# ======================================================================
# Task Arrival Simulator
# ======================================================================

class TaskArrivalSimulator:
    """Generates task arrival events following a Poisson process.

    Wraps `create_random_tasks` and provides an iterator interface
    for the discrete-event simulation engine.
    """

    def __init__(
        self,
        n_tasks: int = 1000,
        arrival_rate: float = 0.5,
        seed: int = 123,
    ) -> None:
        self.tasks = create_random_tasks(n=n_tasks, seed=seed, arrival_rate=arrival_rate)
        self._index = 0

    def __iter__(self):
        return iter(self.tasks)

    def __len__(self):
        return len(self.tasks)

    def next_task(self) -> Optional[Task]:
        """Return the next task or None if exhausted."""
        if self._index >= len(self.tasks):
            return None
        task = self.tasks[self._index]
        self._index += 1
        return task

    def reset(self) -> None:
        self._index = 0


# ======================================================================
# Quick self-test
# ======================================================================

if __name__ == "__main__":
    print("=== Simulator self-test ===")

    # Create VMs and traces
    vms = create_heterogeneous_vms(n=5, seed=42)
    traces = generate_vm_traces(vms, n_steps=200, seed=42)

    # Run monitoring for 50 steps
    monitor = MonitoringSimulator(vms, traces)
    monitor.tick_range(0, 50)

    for vm in vms:
        hist = list(vm.util_history)
        print(f"  {vm}  last_5_cpu_hist={[round(h, 3) for h in hist[-5:]]}")

    # Generate tasks
    task_sim = TaskArrivalSimulator(n_tasks=10, seed=99)
    for t in task_sim:
        print(f"  {t}")

    print("\nSimulator self-test passed ✓")
