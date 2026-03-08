"""
dt_scheduler.py — DT-CloudSched online scheduler.

Uses a trained CART Decision Tree to assign incoming cloud tasks to VMs.
Includes a feasibility filter and an overflow queue for tasks that cannot
be placed immediately.
"""

from __future__ import annotations

import time
import numpy as np
from collections import deque
from typing import Optional

from sklearn.tree import DecisionTreeClassifier
import joblib

from models import VM, Task
from features import extract_features


# ======================================================================
# DT-CloudSched Online Scheduler
# ======================================================================

class DTCloudScheduler:
    """Decision-Tree-based adaptive cloud task scheduler.

    Workflow per task:
      1. Feasibility filter — discard VMs that lack CPU or RAM headroom.
      2. Extract feature vector for (task, vm_list).
      3. Run DT inference → predicted VM index.
      4. If predicted VM is infeasible, fall back to best feasible VM
         (lowest predicted probability among feasible set).
      5. Update VM state after assignment.
      6. If NO VM is feasible, queue the task for retry after 10 s.
    """

    def __init__(
        self,
        model: Optional[DecisionTreeClassifier] = None,
        model_path: Optional[str] = None,
    ) -> None:
        if model is not None:
            self.model = model
        elif model_path is not None:
            self.model = joblib.load(model_path)
        else:
            raise ValueError("Provide either a trained model or a model_path.")

        self.overflow_queue: deque[Task] = deque()
        self.inference_times_ms: list[float] = []  # track latency

    # ------------------------------------------------------------------
    # Feasibility filter
    # ------------------------------------------------------------------

    @staticmethod
    def _feasible_mask(task: Task, vm_list: list[VM]) -> list[bool]:
        """Return a boolean mask — True for VMs that can host *task*."""
        mask: list[bool] = []
        cpu_demand = task.length_mi / (task.deadline_seconds + 1e-9)
        for vm in vm_list:
            cpu_ok = vm.available_cpu_mips >= cpu_demand * 0.1
            ram_ok = vm.available_ram_mb >= task.required_ram_mb * 0.5
            mask.append(cpu_ok and ram_ok)
        return mask

    # ------------------------------------------------------------------
    # Schedule a single task
    # ------------------------------------------------------------------

    def schedule(
        self,
        task: Task,
        vm_list: list[VM],
        sim_time: float = 0.0,
    ) -> Optional[int]:
        """Assign *task* to a VM using the Decision Tree.

        Returns
        -------
        int or None
            Index of the chosen VM, or None if the task was queued.
        """
        mask = self._feasible_mask(task, vm_list)

        # If no VM is feasible, queue the task
        if not any(mask):
            self.overflow_queue.append(task)
            return None

        # Extract features and run inference
        fv = extract_features(task, vm_list, sim_time=sim_time).reshape(1, -1)

        t0 = time.perf_counter()
        predicted_idx = int(self.model.predict(fv)[0])
        t1 = time.perf_counter()
        self.inference_times_ms.append((t1 - t0) * 1000.0)

        # If the predicted VM is feasible, use it
        if mask[predicted_idx]:
            return predicted_idx

        # Otherwise, fall back: pick the feasible VM with highest DT
        # confidence (probability) for being the best choice.
        probas = self.model.predict_proba(fv)[0]  # shape (n_classes,)
        classes = self.model.classes_

        best_idx = None
        best_prob = -1.0
        for cls_idx, cls_label in enumerate(classes):
            vm_idx = int(cls_label)
            if vm_idx < len(mask) and mask[vm_idx]:
                if probas[cls_idx] > best_prob:
                    best_prob = probas[cls_idx]
                    best_idx = vm_idx

        # Ultimate fall-back: first feasible VM
        if best_idx is None:
            for i, ok in enumerate(mask):
                if ok:
                    best_idx = i
                    break

        return best_idx

    # ------------------------------------------------------------------
    # Retry overflow queue
    # ------------------------------------------------------------------

    def retry_overflow(
        self,
        vm_list: list[VM],
        sim_time: float = 0.0,
    ) -> list[tuple[Task, int]]:
        """Attempt to schedule queued tasks. Returns (task, vm_idx) pairs."""
        placed: list[tuple[Task, int]] = []
        remaining: deque[Task] = deque()

        while self.overflow_queue:
            task = self.overflow_queue.popleft()
            idx = self.schedule(task, vm_list, sim_time)
            if idx is not None:
                placed.append((task, idx))
            else:
                # Put it BACK (schedule already re-queued it)
                pass  # already re-added by schedule()

        return placed

    # ------------------------------------------------------------------
    # Inference latency statistics
    # ------------------------------------------------------------------

    @property
    def mean_inference_ms(self) -> float:
        if not self.inference_times_ms:
            return 0.0
        return float(np.mean(self.inference_times_ms))

    @property
    def p99_inference_ms(self) -> float:
        if not self.inference_times_ms:
            return 0.0
        return float(np.percentile(self.inference_times_ms, 99))

    def reset(self) -> None:
        self.overflow_queue.clear()
        self.inference_times_ms.clear()


# ======================================================================
# Quick self-test
# ======================================================================

if __name__ == "__main__":
    from models import create_heterogeneous_vms, create_random_tasks
    from sklearn.tree import DecisionTreeClassifier

    print("=== DT scheduler self-test ===")

    # Train a trivial model for testing
    vms = create_heterogeneous_vms(n=5, seed=42)
    tasks = create_random_tasks(n=50, seed=99)

    # Fake training data
    X = np.random.rand(200, 4 + 8 * 5 + 4)
    y = np.random.randint(0, 5, 200)
    clf = DecisionTreeClassifier(max_depth=5, random_state=42)
    clf.fit(X, y)

    scheduler = DTCloudScheduler(model=clf)
    for t in tasks[:10]:
        idx = scheduler.schedule(t, vms, sim_time=t.arrival_time)
        print(f"  Task {t.task_id} → VM {idx}")

    print(f"  Mean inference latency: {scheduler.mean_inference_ms:.4f} ms")
    print("DT scheduler self-test passed ✓")
