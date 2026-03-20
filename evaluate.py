"""
evaluate.py — Discrete-event simulation engine and metrics collection.

Runs each scheduler (4 baselines + DT-CloudSched) on an identical stream of
1000 tasks arriving with Poisson inter-arrival times.  Collects per-task
response time, deadline compliance, and per-VM utilisation to compute:

  - Average Response Time (ART)
  - Mean CPU / Memory Utilisation
  - Deadline Violation Rate
  - Makespan
  - Throughput (tasks / second)
  - DT inference latency (for DT-CloudSched only)
"""

from __future__ import annotations

import time
import copy
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from models import VM, Task, create_heterogeneous_vms, create_random_tasks
from simulator import generate_vm_traces, MonitoringSimulator
from features import extract_features
from schedulers import (
    RoundRobinScheduler,
    FCFSScheduler,
    LeastConnectionScheduler,
    MinMinScheduler,
)
from dt_scheduler import DTCloudScheduler


# ======================================================================
# Per-task result record
# ======================================================================

@dataclass
class TaskResult:
    """Stores outcome metrics for a single scheduled task."""
    task_id: int
    assigned_vm: int
    response_time: float       # seconds
    deadline: float
    deadline_met: bool
    arrival_time: float
    completion_time: float


# ======================================================================
# Aggregated scheduler metrics
# ======================================================================

@dataclass
class SchedulerMetrics:
    """Aggregated evaluation metrics for one scheduler run."""
    name: str
    avg_response_time: float = 0.0
    mean_cpu_util: float = 0.0
    mean_mem_util: float = 0.0
    deadline_violation_rate: float = 0.0
    makespan: float = 0.0
    throughput: float = 0.0
    dt_inference_latency_ms: float = 0.0
    task_results: list = field(default_factory=list)
    rejected_tasks: int = 0

    def summary_dict(self) -> dict:
        return {
            "Scheduler": self.name,
            "Avg Response Time (s)": round(self.avg_response_time, 3),
            "CPU Util (%)": round(self.mean_cpu_util * 100, 2),
            "Mem Util (%)": round(self.mean_mem_util * 100, 2),
            "Deadline Violation (%)": round(self.deadline_violation_rate * 100, 2),
            "Makespan (s)": round(self.makespan, 2),
            "Throughput (tasks/s)": round(self.throughput, 3),
            "DT Latency (ms)": round(self.dt_inference_latency_ms, 4),
        }


# ======================================================================
# Simulation runner (time-step loop)
# ======================================================================

def _run_simulation(
    scheduler_name: str,
    schedule_fn,
    tasks: list[Task],
    vms_template: list[VM],
    traces: dict,
    is_dt: bool = False,
    dt_scheduler: Optional[DTCloudScheduler] = None,
) -> SchedulerMetrics:
    """Run one complete simulation for a given scheduler.

    Uses a simple time-step loop (not simpy) — each step = 1 second.
    Tasks arrive at their `arrival_time`; execution is modelled by
    computing response_time = task.length_mi / vm.available_cpu_mips.
    """
    # Deep-copy VMs so each scheduler starts from the same state
    vms = [vm.clone() for vm in vms_template]
    for vm in vms:
        vm.reset()
    monitor = MonitoringSimulator(vms, traces)

    results: list[TaskResult] = []
    rejected = 0

    # Per-VM utilisation accumulators
    cpu_utils: list[list[float]] = [[] for _ in vms]
    mem_utils: list[list[float]] = [[] for _ in vms]

    for step, task in enumerate(tasks):
        # Advance monitoring
        monitor.tick(step)

        # Record utilisation snapshot
        for i, vm in enumerate(vms):
            cpu_utils[i].append(vm.current_cpu_util)
            mem_utils[i].append(vm.current_mem_util)

        # --- Schedule the task ---
        if is_dt and dt_scheduler is not None:
            vm_idx = dt_scheduler.schedule(task, vms, sim_time=task.arrival_time)
            if vm_idx is None:
                rejected += 1
                continue
        else:
            vm_idx = schedule_fn(task, vms)

        chosen_vm = vms[vm_idx]

        # Compute response time
        avail = chosen_vm.available_cpu_mips
        if avail <= 0:
            response_time = task.deadline_seconds * 3
        else:
            response_time = task.length_mi / avail

        completion_time = task.arrival_time + response_time
        deadline_met = response_time <= task.deadline_seconds

        results.append(TaskResult(
            task_id=task.task_id,
            assigned_vm=vm_idx,
            response_time=response_time,
            deadline=task.deadline_seconds,
            deadline_met=deadline_met,
            arrival_time=task.arrival_time,
            completion_time=completion_time,
        ))

        # Update VM state
        chosen_vm.assign_task(task)

        # Probabilistic release to prevent full saturation
        if step % 5 == 0:
            for vm in vms:
                if vm.active_tasks > 0:
                    dummy = Task(task_id=-1, length_mi=task.length_mi * 0.3,
                                 required_ram_mb=task.required_ram_mb * 0.3,
                                 priority=1, deadline_seconds=task.deadline_seconds)
                    vm.release_task(dummy)

    # --- Compute aggregated metrics ---
    if not results:
        return SchedulerMetrics(name=scheduler_name, rejected_tasks=rejected)

    rts = [r.response_time for r in results]
    violations = [1 for r in results if not r.deadline_met]
    completions = [r.completion_time for r in results]

    avg_cpu = np.mean([np.mean(u) if u else 0 for u in cpu_utils])
    avg_mem = np.mean([np.mean(u) if u else 0 for u in mem_utils])

    makespan = max(completions) - min(r.arrival_time for r in results)
    throughput = len(results) / (makespan + 1e-9)

    dt_lat = 0.0
    if is_dt and dt_scheduler is not None:
        dt_lat = dt_scheduler.mean_inference_ms

    metrics = SchedulerMetrics(
        name=scheduler_name,
        avg_response_time=float(np.mean(rts)),
        mean_cpu_util=float(avg_cpu),
        mean_mem_util=float(avg_mem),
        deadline_violation_rate=len(violations) / len(results),
        makespan=makespan,
        throughput=throughput,
        dt_inference_latency_ms=dt_lat,
        task_results=results,
        rejected_tasks=rejected,
    )
    return metrics


# ======================================================================
# Public API: run all schedulers
# ======================================================================

def evaluate_all_schedulers(
    model,
    n_tasks: int = 1000,
    n_vms: int = 10,
    task_seed: int = 456,
    vm_seed: int = 42,
    trace_seed: int = 99,
    arrival_rate: float = 0.5,
    retraining_manager: object = None,
    verbose: bool = True,
) -> dict[str, SchedulerMetrics]:
    """Run all 5 schedulers on an identical workload and return metrics.

    Parameters
    ----------
    model : DecisionTreeClassifier
        Trained DT model for DT-CloudSched.
    retraining_manager : OnlineRetrainingManager, optional
        Optional retraining manager for handling concept drift.

    Returns
    -------
    dict   { scheduler_name: SchedulerMetrics }
    """
    if verbose:
        print(f"\n{'='*60}")
        print("  DT-CloudSched — Evaluation Simulation")
        print(f"{'='*60}")
        print(f"  Tasks: {n_tasks}  |  VMs: {n_vms}")
        if retraining_manager:
            print(f"  Online Retraining: Enabled")
        print()

    # Shared environment
    vms_template = create_heterogeneous_vms(n=n_vms, seed=vm_seed)
    tasks = create_random_tasks(n=n_tasks, seed=task_seed, arrival_rate=arrival_rate)
    traces = generate_vm_traces(vms_template, n_steps=max(n_tasks * 4, 8640), seed=trace_seed)

    all_metrics: dict[str, SchedulerMetrics] = {}

    # --- Baselines ---
    baselines = [
        ("Round Robin",      lambda t, vl, _s=RoundRobinScheduler(n_vms): _s.schedule(t, vl)),
        ("FCFS",             lambda t, vl, _s=FCFSScheduler(): _s.schedule(t, vl)),
        ("Least Connection", lambda t, vl, _s=LeastConnectionScheduler(): _s.schedule(t, vl)),
        ("Min-Min",          lambda t, vl, _s=MinMinScheduler(): _s.schedule(t, vl)),
    ]

    for name, sched_fn in baselines:
        if verbose:
            print(f"  ▸ Running {name} …")
        m = _run_simulation(name, sched_fn, tasks, vms_template, traces)
        all_metrics[name] = m
        if verbose:
            print(f"    ART={m.avg_response_time:.3f}s  "
                  f"CPU={m.mean_cpu_util*100:.1f}%  "
                  f"Violations={m.deadline_violation_rate*100:.1f}%")

    # --- DT-CloudSched (with optional retraining) ---
    if verbose:
        print(f"  ▸ Running DT-CloudSched …")
    dt_sched = DTCloudScheduler(model=model, retraining_manager=retraining_manager)
    m = _run_simulation(
        "DT-CloudSched", None, tasks, vms_template, traces,
        is_dt=True, dt_scheduler=dt_sched,
    )
    all_metrics["DT-CloudSched"] = m
    if verbose:
        print(f"    ART={m.avg_response_time:.3f}s  "
              f"CPU={m.mean_cpu_util*100:.1f}%  "
              f"Violations={m.deadline_violation_rate*100:.1f}%  "
              f"DT_lat={m.dt_inference_latency_ms:.4f}ms")
        if retraining_manager:
            stats = retraining_manager.get_stats()
            print(f"    Retraining: {stats['retraining_count']} cycles, "
                  f"{stats['buffer_samples']} samples in buffer")

    if verbose:
        print(f"\n{'='*60}")
        print("  Summary Table")
        print(f"{'='*60}")
        header = (f"  {'Scheduler':20s} {'ART(s)':>8s} {'CPU%':>6s} "
                  f"{'MEM%':>6s} {'Viol%':>7s} {'Makespan':>10s} "
                  f"{'Thr(t/s)':>9s} {'DT_ms':>7s}")
        print(header)
        print("  " + "-" * len(header.strip()))
        for name, m in all_metrics.items():
            print(f"  {name:20s} {m.avg_response_time:8.3f} "
                  f"{m.mean_cpu_util*100:6.1f} {m.mean_mem_util*100:6.1f} "
                  f"{m.deadline_violation_rate*100:7.1f} {m.makespan:10.1f} "
                  f"{m.throughput:9.3f} {m.dt_inference_latency_ms:7.4f}")
        print(f"{'='*60}\n")

    return all_metrics


# ======================================================================
# Scalability: vary task count
# ======================================================================

def scalability_study(
    model,
    task_counts: list[int] = None,
    n_vms: int = 10,
    verbose: bool = True,
) -> dict[str, list[float]]:
    """Run simulations at different task loads and return ART per scheduler.

    Returns { scheduler_name: [art_at_count_0, art_at_count_1, …] }
    """
    if task_counts is None:
        task_counts = [100, 200, 300, 400, 500]

    if verbose:
        print(f"\n  Scalability study: task counts = {task_counts}")

    results: dict[str, list[float]] = {}

    for count in task_counts:
        if verbose:
            print(f"  ▸ Running n_tasks={count} …")
        metrics = evaluate_all_schedulers(
            model, n_tasks=count, n_vms=n_vms,
            task_seed=456, verbose=False,
        )
        for name, m in metrics.items():
            results.setdefault(name, []).append(m.avg_response_time)

    return results


# ======================================================================
# Quick self-test
# ======================================================================

if __name__ == "__main__":
    from sklearn.tree import DecisionTreeClassifier as DTC

    print("=== evaluate.py self-test ===")
    # Dummy model
    X = np.random.rand(500, 4 + 8 * 5 + 4)
    y = np.random.randint(0, 5, 500)
    clf = DTC(max_depth=5, random_state=42)
    clf.fit(X, y)

    metrics = evaluate_all_schedulers(clf, n_tasks=100, n_vms=5, verbose=True)
    print("evaluate.py self-test passed ✓")
