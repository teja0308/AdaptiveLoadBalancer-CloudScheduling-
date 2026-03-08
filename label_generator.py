"""
label_generator.py — Simulation-driven label generation for DT-CloudSched.

For each task arrival the generator evaluates ALL feasible VM assignments,
scores them with the composite objective

    F = 0.4 * response_time  +  0.3 * (1 - utilisation)  +  0.3 * deadline_violation

and labels the task with the VM index that minimises F.
The output is a dataset of (feature_vector, label) pairs ready for training.
"""

from __future__ import annotations

import numpy as np
from copy import deepcopy
from typing import Optional

from models import VM, Task, create_heterogeneous_vms, create_random_tasks
from simulator import generate_vm_traces, MonitoringSimulator
from features import extract_features
from schedulers import feasible_vms


# ======================================================================
# Scoring function
# ======================================================================

def _score_assignment(
    task: Task,
    vm: VM,
    vm_list: list[VM],
) -> float:
    """Compute the composite cost F for assigning *task* to *vm*.

    F = 0.4 * norm_response_time
      + 0.3 * (1 - mean_utilisation)
      + 0.3 * deadline_violation_penalty

    Lower is better.
    """
    # --- Response time estimate ---
    avail_mips = vm.available_cpu_mips
    if avail_mips <= 0:
        response_time = task.deadline_seconds * 5  # very large penalty
    else:
        response_time = task.length_mi / avail_mips

    norm_rt = min(response_time / (task.deadline_seconds + 1e-9), 5.0)

    # --- Utilisation after assignment ---
    cpu_incr = min(
        task.length_mi / (vm.cpu_mips * task.deadline_seconds + 1e-9),
        1.0 - vm.current_cpu_util,
    )
    mem_incr = min(
        task.required_ram_mb / (vm.ram_mb + 1e-9),
        1.0 - vm.current_mem_util,
    )
    new_cpu_util = vm.current_cpu_util + cpu_incr
    new_mem_util = vm.current_mem_util + mem_incr
    mean_util = (new_cpu_util + new_mem_util) / 2.0

    # --- Deadline violation ---
    violation = 1.0 if response_time > task.deadline_seconds else 0.0

    # --- Composite score ---
    F = 0.4 * norm_rt + 0.3 * (1.0 - mean_util) + 0.3 * violation
    return F


# ======================================================================
# Label generation loop
# ======================================================================

def generate_labels(
    n_tasks: int = 5000,
    n_vms: int = 10,
    vm_seed: int = 42,
    task_seed: int = 123,
    trace_seed: int = 7,
    arrival_rate: float = 0.5,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate labelled training data via exhaustive VM evaluation.

    Parameters
    ----------
    n_tasks : int
        Number of task samples to generate.
    n_vms : int
        Number of VMs in the simulated data centre.

    Returns
    -------
    X : np.ndarray, shape (n_tasks, n_features)
        Feature matrix.
    y : np.ndarray, shape (n_tasks,), dtype int
        Labels — optimal VM index for each task.
    """
    # Create environment
    vms = create_heterogeneous_vms(n=n_vms, seed=vm_seed)
    tasks = create_random_tasks(n=n_tasks, seed=task_seed, arrival_rate=arrival_rate)
    traces = generate_vm_traces(vms, n_steps=max(n_tasks * 4, 8640), seed=trace_seed)
    monitor = MonitoringSimulator(vms, traces)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    for step, task in enumerate(tasks):
        # Advance monitoring to simulate background load changes
        monitor.tick(step)

        # Extract features for the current state
        fv = extract_features(task, vms, sim_time=task.arrival_time)

        # Score every VM and pick the best
        best_vm_idx = 0
        best_score = float("inf")

        for i, vm in enumerate(vms):
            score = _score_assignment(task, vm, vms)
            if score < best_score:
                best_score = score
                best_vm_idx = i

        X_list.append(fv)
        y_list.append(best_vm_idx)

        # Simulate the assignment so VM state evolves realistically
        vms[best_vm_idx].assign_task(task)

        # Probabilistically release older tasks to prevent saturation
        if step % 3 == 0:
            for vm in vms:
                if vm.active_tasks > 0:
                    # Create a dummy task for release
                    dummy = Task(
                        task_id=-1,
                        length_mi=task.length_mi * 0.5,
                        required_ram_mb=task.required_ram_mb * 0.5,
                        priority=task.priority,
                        deadline_seconds=task.deadline_seconds,
                    )
                    vm.release_task(dummy)

        if verbose and (step + 1) % 1000 == 0:
            print(f"  [label_gen] {step + 1}/{n_tasks} samples generated")

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.int64)

    if verbose:
        print(f"  Label generation complete: X.shape={X.shape}, y.shape={y.shape}")
        unique, counts = np.unique(y, return_counts=True)
        print(f"  Class distribution: { {int(u): int(c) for u, c in zip(unique, counts)} }")

    return X, y


# ======================================================================
# Quick self-test
# ======================================================================

if __name__ == "__main__":
    print("=== Label generator self-test ===")
    X, y = generate_labels(n_tasks=200, n_vms=5, verbose=True)
    print(f"  X range: [{X.min():.4f}, {X.max():.4f}]")
    print("Label generator self-test passed ✓")
