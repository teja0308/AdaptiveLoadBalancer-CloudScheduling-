"""
features.py — Feature engineering pipeline for DT-CloudSched.

Builds a flat numpy feature vector from a (Task, VM-list) pair for the
Decision Tree classifier.  Feature groups:

  1. Task features          — normalised length, RAM, priority, deadline
  2. Per-VM features (×M)   — CPU util, mem util, active tasks, capacity
                               tiers, available CPU/RAM, CPU-trend slope,
                               bandwidth, network latency
  3. Temporal features       — sin/cos of hour-of-day and day-of-week
"""

from __future__ import annotations

import numpy as np
from typing import Sequence

from models import VM, Task


# ======================================================================
# Normalisation constants (rough upper bounds for min–max scaling)
# ======================================================================
_MAX_TASK_LENGTH  = 50_000.0   # MI
_MAX_TASK_RAM     = 4_096.0    # MB
_MAX_PRIORITY     = 3.0
_MAX_DEADLINE     = 200.0      # seconds
_MAX_CPU_MIPS     = 8_000.0
_MAX_RAM_MB       = 16_384.0
_MAX_ACTIVE_TASKS = 50.0
_MAX_BANDWIDTH    = 5_000.0    # Mbps (typical high-speed network)
_MAX_LATENCY      = 100.0      # milliseconds


# ======================================================================
# Utility: OLS slope of a small series
# ======================================================================

def _ols_slope(series: Sequence[float]) -> float:
    """Ordinary-least-squares slope of *series* vs its index.

    Used to compute the CPU utilisation trend over the last 18 readings.
    Returns 0.0 if the series has fewer than 2 points.
    """
    n = len(series)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    y = np.asarray(series, dtype=np.float64)
    x_mean = x.mean()
    y_mean = y.mean()
    denom = np.sum((x - x_mean) ** 2)
    if denom == 0:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y_mean)) / denom)


# ======================================================================
# Core feature extraction
# ======================================================================

def extract_features(task: Task, vm_list: list[VM], sim_time: float = 0.0) -> np.ndarray:
    """Build a flat feature vector for the (task, vm_list) pair.

    Parameters
    ----------
    task : Task
        The incoming cloud task.
    vm_list : list[VM]
        All VMs in the data centre (order must be consistent).
    sim_time : float
        Current simulation wall-clock time in seconds (used for temporal
        features).

    Returns
    -------
    np.ndarray  (1-D, dtype float64)
        Feature vector of length  4 + 10*M + 4  where M = len(vm_list).
        (Increased from 8*M to 10*M to include bandwidth and latency per VM)
    """
    features: list[float] = []

    # ------------------------------------------------------------------
    # 1.  Task features  (4 values)
    # ------------------------------------------------------------------
    features.append(task.length_mi / _MAX_TASK_LENGTH)
    features.append(task.required_ram_mb / _MAX_TASK_RAM)
    features.append(task.priority / _MAX_PRIORITY)
    features.append(task.deadline_seconds / _MAX_DEADLINE)

    # ------------------------------------------------------------------
    # 2.  Per-VM features  (10 values per VM)
    # ------------------------------------------------------------------
    for vm in vm_list:
        features.append(vm.current_cpu_util)                        # [0,1]
        features.append(vm.current_mem_util)                        # [0,1]
        features.append(vm.active_tasks / _MAX_ACTIVE_TASKS)        # normalised
        features.append(vm.cpu_capacity_tier / 2.0)                 # {0, 0.5, 1}
        features.append(vm.ram_capacity_tier / 2.0)                 # {0, 0.5, 1}
        features.append(vm.available_cpu_mips / _MAX_CPU_MIPS)      # [0,1]
        features.append(vm.available_ram_mb / _MAX_RAM_MB)          # [0,1]
        # CPU utilisation trend (slope over last 18 readings)
        features.append(_ols_slope(list(vm.util_history)))
        # Network-aware features
        features.append(vm.bandwidth / _MAX_BANDWIDTH)              # normalised
        features.append(vm.network_latency_ms / _MAX_LATENCY)       # normalised

    # ------------------------------------------------------------------
    # 3.  Temporal features  (4 values — sin/cos of hour & day)
    # ------------------------------------------------------------------
    hour_of_day = (sim_time % 86400) / 3600.0        # 0–24
    day_of_week = (sim_time % 604800) / 86400.0      # 0–7

    features.append(np.sin(2 * np.pi * hour_of_day / 24.0))
    features.append(np.cos(2 * np.pi * hour_of_day / 24.0))
    features.append(np.sin(2 * np.pi * day_of_week / 7.0))
    features.append(np.cos(2 * np.pi * day_of_week / 7.0))

    return np.array(features, dtype=np.float64)
    # 1.  Task features  (4 values)
    # ------------------------------------------------------------------
    features.append(task.length_mi / _MAX_TASK_LENGTH)
    features.append(task.required_ram_mb / _MAX_TASK_RAM)
    features.append(task.priority / _MAX_PRIORITY)
    features.append(task.deadline_seconds / _MAX_DEADLINE)

    # ------------------------------------------------------------------
    # 2.  Per-VM features  (8 values per VM)
    # ------------------------------------------------------------------
    for vm in vm_list:
        features.append(vm.current_cpu_util)                        # [0,1]
        features.append(vm.current_mem_util)                        # [0,1]
        features.append(vm.active_tasks / _MAX_ACTIVE_TASKS)        # normalised
        features.append(vm.cpu_capacity_tier / 2.0)                 # {0, 0.5, 1}
        features.append(vm.ram_capacity_tier / 2.0)                 # {0, 0.5, 1}
        features.append(vm.available_cpu_mips / _MAX_CPU_MIPS)      # [0,1]
        features.append(vm.available_ram_mb / _MAX_RAM_MB)          # [0,1]
        # CPU utilisation trend (slope over last 18 readings)
        features.append(_ols_slope(list(vm.util_history)))

    # ------------------------------------------------------------------
    # 3.  Temporal features  (4 values — sin/cos of hour & day)
    # ------------------------------------------------------------------
    hour_of_day = (sim_time % 86400) / 3600.0        # 0–24
    day_of_week = (sim_time % 604800) / 86400.0      # 0–7

    features.append(np.sin(2 * np.pi * hour_of_day / 24.0))
    features.append(np.cos(2 * np.pi * hour_of_day / 24.0))
    features.append(np.sin(2 * np.pi * day_of_week / 7.0))
    features.append(np.cos(2 * np.pi * day_of_week / 7.0))

    return np.array(features, dtype=np.float64)


def feature_names(n_vms: int) -> list[str]:
    """Return human-readable names for every feature dimension.

    Useful for interpreting feature importances from the Decision Tree.
    Now includes network-aware features (bandwidth and latency).
    """
    names: list[str] = [
        "task_length", "task_ram", "task_priority", "task_deadline",
    ]
    for i in range(n_vms):
        prefix = f"vm{i}_"
        names += [
            prefix + "cpu_util",
            prefix + "mem_util",
            prefix + "active_tasks",
            prefix + "cpu_tier",
            prefix + "ram_tier",
            prefix + "avail_cpu",
            prefix + "avail_ram",
            prefix + "cpu_trend",
            prefix + "bandwidth",      # NEW: network bandwidth
            prefix + "latency",        # NEW: network latency
        ]
    names += ["sin_hour", "cos_hour", "sin_day", "cos_day"]
    return names


# ======================================================================
# Quick self-test
# ======================================================================

if __name__ == "__main__":
    from models import create_heterogeneous_vms, create_random_tasks

    vms = create_heterogeneous_vms(n=5, seed=42)
    tasks = create_random_tasks(n=3, seed=99)

    for t in tasks:
        fv = extract_features(t, vms, sim_time=t.arrival_time)
        print(f"Task {t.task_id}: feature vector length = {len(fv)}")
        print(f"  first 8 values: {fv[:8].round(4)}")

    names = feature_names(5)
    print(f"\nFeature names ({len(names)} total): {names[:12]} ...")
    print("Feature engineering self-test passed ✓")
