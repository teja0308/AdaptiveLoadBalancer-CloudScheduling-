"""
models.py — VM and Task data models for DT-CloudSched.

Defines the core data structures used throughout the scheduling simulation:
  - VM: Virtual Machine with CPU, RAM, bandwidth, utilization tracking.
  - Task: Cloud task with length, RAM requirement, priority, and deadline.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
from typing import Optional
import numpy as np


# ---------------------------------------------------------------------------
# Virtual Machine
# ---------------------------------------------------------------------------
@dataclass
class VM:
    """Represents a Virtual Machine in the cloud data centre.

    Attributes:
        vm_id:              Unique identifier for the VM.
        cpu_mips:           CPU capacity in millions of instructions per second.
        ram_mb:             Total RAM in megabytes.
        bandwidth:          Network bandwidth in Mbps.
        network_latency_ms: Average network latency to reach this VM (milliseconds).
        current_cpu_util:   Current CPU utilisation in [0, 1].
        current_mem_util:   Current memory utilisation in [0, 1].
        active_tasks:       Number of tasks currently executing on this VM.
        util_history:       Circular buffer of the last 18 CPU utilisation readings.
        mem_history:        Circular buffer of the last 18 memory utilisation readings.
    """

    vm_id: int
    cpu_mips: float
    ram_mb: float
    bandwidth: float = 1000.0                       # Mbps, default 1 Gbps
    network_latency_ms: float = 1.0                 # milliseconds, default 1ms
    current_cpu_util: float = 0.0                    # [0, 1]
    current_mem_util: float = 0.0                    # [0, 1]
    active_tasks: int = 0
    # Circular buffer of last 18 utilisation readings (≈ 3 minutes at 10 s)
    util_history: deque = field(default_factory=lambda: deque(maxlen=18))
    mem_history: deque = field(default_factory=lambda: deque(maxlen=18))

    def __post_init__(self) -> None:
        """Seed the history buffers with the initial utilisation values."""
        if len(self.util_history) == 0:
            for _ in range(18):
                self.util_history.append(self.current_cpu_util)
        if len(self.mem_history) == 0:
            for _ in range(18):
                self.mem_history.append(self.current_mem_util)

    # ----- Derived properties ------------------------------------------------

    @property
    def available_cpu_mips(self) -> float:
        """MIPS capacity still available on this VM."""
        return self.cpu_mips * (1.0 - self.current_cpu_util)

    @property
    def available_ram_mb(self) -> float:
        """RAM (MB) still available on this VM."""
        return self.ram_mb * (1.0 - self.current_mem_util)

    @property
    def cpu_capacity_tier(self) -> int:
        """Discretise CPU capacity into 3 tiers (0=low, 1=mid, 2=high)."""
        if self.cpu_mips < 2000:
            return 0
        elif self.cpu_mips < 4000:
            return 1
        else:
            return 2

    @property
    def ram_capacity_tier(self) -> int:
        """Discretise RAM capacity into 3 tiers (0=low, 1=mid, 2=high)."""
        if self.ram_mb < 4096:
            return 0
        elif self.ram_mb < 8192:
            return 1
        else:
            return 2

    # ----- State updates -----------------------------------------------------

    def record_utilisation(self, cpu_util: float, mem_util: float) -> None:
        """Push new readings into the circular buffers and update current."""
        self.current_cpu_util = np.clip(cpu_util, 0.0, 1.0)
        self.current_mem_util = np.clip(mem_util, 0.0, 1.0)
        self.util_history.append(self.current_cpu_util)
        self.mem_history.append(self.current_mem_util)

    def assign_task(self, task: "Task") -> None:
        """Update VM state when a new task is assigned to it."""
        self.active_tasks += 1
        # Estimate incremental CPU load from the task
        cpu_load_increment = min(
            task.length_mi / (self.cpu_mips * task.deadline_seconds + 1e-9),
            1.0 - self.current_cpu_util,
        )
        mem_load_increment = min(
            task.required_ram_mb / (self.ram_mb + 1e-9),
            1.0 - self.current_mem_util,
        )
        self.record_utilisation(
            self.current_cpu_util + cpu_load_increment,
            self.current_mem_util + mem_load_increment,
        )

    def release_task(self, task: "Task") -> None:
        """Update VM state when a task finishes."""
        self.active_tasks = max(0, self.active_tasks - 1)
        cpu_release = min(
            task.length_mi / (self.cpu_mips * task.deadline_seconds + 1e-9),
            self.current_cpu_util,
        )
        mem_release = min(
            task.required_ram_mb / (self.ram_mb + 1e-9),
            self.current_mem_util,
        )
        self.record_utilisation(
            self.current_cpu_util - cpu_release,
            self.current_mem_util - mem_release,
        )

    def reset(self) -> None:
        """Reset VM to idle state (used between simulation runs)."""
        self.current_cpu_util = 0.0
        self.current_mem_util = 0.0
        self.active_tasks = 0
        self.util_history.clear()
        self.mem_history.clear()
        for _ in range(18):
            self.util_history.append(0.0)
            self.mem_history.append(0.0)

    def clone(self) -> "VM":
        """Return a deep-ish copy (new history buffers)."""
        v = VM(
            vm_id=self.vm_id,
            cpu_mips=self.cpu_mips,
            ram_mb=self.ram_mb,
            bandwidth=self.bandwidth,
            network_latency_ms=self.network_latency_ms,
            current_cpu_util=self.current_cpu_util,
            current_mem_util=self.current_mem_util,
            active_tasks=self.active_tasks,
        )
        v.util_history = deque(self.util_history, maxlen=18)
        v.mem_history = deque(self.mem_history, maxlen=18)
        return v

    def __repr__(self) -> str:
        return (
            f"VM(id={self.vm_id}, mips={self.cpu_mips}, ram={self.ram_mb}MB, "
            f"bw={self.bandwidth}Mbps, lat={self.network_latency_ms}ms, "
            f"cpu_u={self.current_cpu_util:.2f}, mem_u={self.current_mem_util:.2f}, "
            f"tasks={self.active_tasks})"
        )


# ---------------------------------------------------------------------------
# Cloud Task
# ---------------------------------------------------------------------------
@dataclass
class Task:
    """Represents a cloud task (cloudlet) submitted by a user.

    Attributes:
        task_id:          Unique identifier.
        length_mi:        Computational length in millions of instructions (MI).
        required_ram_mb:  RAM required to execute (MB).
        priority:         Priority level — 1 (low), 2 (medium), 3 (high).
        deadline_seconds: Maximum acceptable response time in seconds.
        arrival_time:     Simulation time at which the task arrives.
    """

    task_id: int
    length_mi: float
    required_ram_mb: float
    priority: int = 2                   # 1=low, 2=medium, 3=high
    deadline_seconds: float = 60.0      # default 60 s
    arrival_time: float = 0.0           # set by the simulator

    # ----- Derived helpers ---------------------------------------------------

    @property
    def estimated_exec_time(self) -> float:
        """Rough execution time on a 1000 MIPS machine (in seconds)."""
        return self.length_mi / 1000.0

    def exec_time_on(self, vm: VM) -> float:
        """Estimated execution time on a specific VM (in seconds).

        Uses the VM's available MIPS, not total, so it reflects current load.
        """
        avail = vm.available_cpu_mips
        if avail <= 0:
            return float("inf")
        return self.length_mi / avail

    def __repr__(self) -> str:
        return (
            f"Task(id={self.task_id}, MI={self.length_mi:.0f}, "
            f"ram={self.required_ram_mb:.0f}MB, pri={self.priority}, "
            f"dl={self.deadline_seconds:.1f}s, arr={self.arrival_time:.2f})"
        )


# ---------------------------------------------------------------------------
# Convenience factory helpers
# ---------------------------------------------------------------------------

def create_heterogeneous_vms(n: int = 10, seed: int = 42) -> list[VM]:
    """Create *n* heterogeneous VMs with varied capacities.

    VM specs are drawn from three tiers that loosely mirror real cloud
    instance families (small / medium / large).
    Network latency is randomly assigned based on VM tier.
    """
    rng = np.random.RandomState(seed)

    # Define three VM tiers: (cpu_mips_range, ram_mb_range, bw_range, latency_range_ms)
    tiers = [
        ((1000, 2000), (2048, 4096), (500, 1000), (0.5, 2.0)),              # small
        ((2000, 4000), (4096, 8192), (1000, 2000), (1.0, 3.0)),              # medium
        ((4000, 8000), (8192, 16384), (2000, 5000), (2.0, 5.0)),             # large
    ]

    vms: list[VM] = []
    for i in range(n):
        tier = tiers[i % len(tiers)]
        cpu = rng.randint(*tier[0])
        ram = rng.randint(*tier[1])
        bw = rng.randint(*tier[2])
        latency = rng.uniform(*tier[3])
        vms.append(
            VM(
                vm_id=i,
                cpu_mips=float(cpu),
                ram_mb=float(ram),
                bandwidth=float(bw),
                network_latency_ms=latency,
            )
        )
    return vms


def create_random_tasks(
    n: int = 1000,
    seed: int = 123,
    arrival_rate: float = 0.5,
) -> list[Task]:
    """Generate *n* random tasks with Poisson inter-arrival times.

    Task attributes are sampled to mimic realistic cloud workload diversity.
    """
    rng = np.random.RandomState(seed)

    tasks: list[Task] = []
    current_time = 0.0

    for i in range(n):
        # Poisson inter-arrival (exponential gaps)
        gap = rng.exponential(1.0 / arrival_rate)
        current_time += gap

        length = rng.uniform(500, 50000)           # 500–50 000 MI
        ram = rng.choice([256, 512, 1024, 2048, 4096])
        priority = int(rng.choice([1, 2, 3], p=[0.3, 0.5, 0.2]))
        # Deadline proportional to task length (with some slack)
        base_time = length / 3000.0                # time on a mid-range VM
        deadline = base_time * rng.uniform(1.2, 3.0)

        tasks.append(
            Task(
                task_id=i,
                length_mi=length,
                required_ram_mb=float(ram),
                priority=priority,
                deadline_seconds=deadline,
                arrival_time=current_time,
            )
        )

    return tasks
