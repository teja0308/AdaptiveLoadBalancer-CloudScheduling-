"""
schedulers.py — Baseline scheduling algorithms for comparison.

Implements four classic cloud task-scheduling heuristics:
  1. Round Robin
  2. FCFS  (First Come First Served — assigns to first available VM)
  3. Least Connection  (fewest active tasks)
  4. Min-Min  (earliest estimated completion time)
"""

from __future__ import annotations

from typing import Optional
from models import VM, Task


# ======================================================================
# Helper: feasible VM filter
# ======================================================================

def feasible_vms(task: Task, vm_list: list[VM]) -> list[VM]:
    """Return VMs that can accommodate *task*'s CPU and RAM demands."""
    result: list[VM] = []
    for vm in vm_list:
        # CPU feasibility: VM must have enough spare MIPS
        cpu_demand = task.length_mi / (task.deadline_seconds + 1e-9)
        if vm.available_cpu_mips >= cpu_demand * 0.1:  # relaxed threshold
            # RAM feasibility
            if vm.available_ram_mb >= task.required_ram_mb * 0.5:
                result.append(vm)
    # Fall back to all VMs if no feasible one found (avoids starvation)
    return result if result else vm_list


# ======================================================================
# 1. Round Robin
# ======================================================================

class RoundRobinScheduler:
    """Assigns tasks to VMs in a cyclic order."""

    def __init__(self, n_vms: int) -> None:
        self.n_vms = n_vms
        self._counter = 0

    def schedule(self, task: Task, vm_list: list[VM]) -> int:
        """Return the index of the chosen VM."""
        idx = self._counter % self.n_vms
        self._counter += 1
        return idx

    def reset(self) -> None:
        self._counter = 0


# ======================================================================
# 2. FCFS (First Come First Served)
# ======================================================================

class FCFSScheduler:
    """Assigns each task to the first VM that is feasible.

    In practice this means VM 0 gets loaded first, then VM 1, etc.
    """

    def schedule(self, task: Task, vm_list: list[VM]) -> int:
        feas = feasible_vms(task, vm_list)
        return vm_list.index(feas[0])

    def reset(self) -> None:
        pass


# ======================================================================
# 3. Least Connection
# ======================================================================

class LeastConnectionScheduler:
    """Assigns the task to the VM with the fewest active tasks."""

    def schedule(self, task: Task, vm_list: list[VM]) -> int:
        best_idx = 0
        best_count = float("inf")
        for i, vm in enumerate(vm_list):
            if vm.active_tasks < best_count:
                best_count = vm.active_tasks
                best_idx = i
        return best_idx

    def reset(self) -> None:
        pass


# ======================================================================
# 4. Min-Min
# ======================================================================

class MinMinScheduler:
    """Assigns the task to the VM with the earliest estimated completion.

    Completion time = current_time + task.length_mi / vm.available_cpu_mips
    """

    def schedule(self, task: Task, vm_list: list[VM]) -> int:
        best_idx = 0
        best_ect = float("inf")
        for i, vm in enumerate(vm_list):
            avail = vm.available_cpu_mips
            if avail <= 0:
                ect = float("inf")
            else:
                ect = task.length_mi / avail
            if ect < best_ect:
                best_ect = ect
                best_idx = i
        return best_idx

    def reset(self) -> None:
        pass


# ======================================================================
# Registry for convenient iteration
# ======================================================================

BASELINE_SCHEDULERS = {
    "Round Robin": RoundRobinScheduler,
    "FCFS": FCFSScheduler,
    "Least Connection": LeastConnectionScheduler,
    "Min-Min": MinMinScheduler,
}


# ======================================================================
# Quick self-test
# ======================================================================

if __name__ == "__main__":
    from models import create_heterogeneous_vms, create_random_tasks

    vms = create_heterogeneous_vms(n=5, seed=42)
    tasks = create_random_tasks(n=10, seed=99)

    for name, cls in BASELINE_SCHEDULERS.items():
        sched = cls(n_vms=len(vms)) if name == "Round Robin" else cls()
        assignments = [sched.schedule(t, vms) for t in tasks]
        print(f"{name:20s} → assignments: {assignments}")

    print("\nSchedulers self-test passed ✓")
