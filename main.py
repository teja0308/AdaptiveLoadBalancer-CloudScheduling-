"""
main.py — Entry point for the DT-CloudSched pipeline.

Runs the full end-to-end pipeline with a single command:
    python main.py

Steps:
  1. Generate labelled training data (simulation-driven)
  2. Train the CART Decision Tree with 5-fold CV
  3. Evaluate all 5 schedulers on 1000-task workload
  4. Run scalability study (100–500 tasks)
  5. Generate all comparison plots
"""

from __future__ import annotations

import time
import sys
import os

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    """Run the complete DT-CloudSched research pipeline."""
    print("=" * 65)
    print("   DT-CloudSched — Decision Tree Cloud Task Scheduler")
    print("   Full Pipeline Execution")
    print("=" * 65)

    t_start = time.time()

    # ==================================================================
    # Step 1 & 2: Generate training data and train the Decision Tree
    # ==================================================================
    print("\n▶ STEP 1/5  Generating training data & training Decision Tree …")
    from train import build_and_train

    N_VMS = 10          # number of VMs in the data centre
    N_TRAIN = 5000      # training samples

    model, X_train, y_train = build_and_train(
        n_tasks=N_TRAIN,
        n_vms=N_VMS,
        model_save_path="dt_cloudsched_model.joblib",
        verbose=True,
    )
    print(f"  Training complete.  Model depth={model.get_depth()}, "
          f"leaves={model.get_n_leaves()}")

    # ==================================================================
    # Step 3: Evaluate all schedulers
    # ==================================================================
    print("\n▶ STEP 2/5  Evaluating all schedulers on 1000-task workload …")
    from evaluate import evaluate_all_schedulers, scalability_study

    metrics = evaluate_all_schedulers(
        model,
        n_tasks=1000,
        n_vms=N_VMS,
        task_seed=456,
        vm_seed=42,
        trace_seed=99,
        arrival_rate=0.5,
        verbose=True,
    )

    # ==================================================================
    # Step 4: Scalability study
    # ==================================================================
    print("\n▶ STEP 3/5  Scalability study (varying task load) …")
    task_counts = [100, 200, 300, 400, 500]
    scalability_data = scalability_study(
        model,
        task_counts=task_counts,
        n_vms=N_VMS,
        verbose=True,
    )

    # ==================================================================
    # Step 5: Generate all plots
    # ==================================================================
    print("\n▶ STEP 4/5  Generating plots …")
    from visualize import generate_all_plots

    plot_paths = generate_all_plots(
        metrics=metrics,
        model=model,
        scalability_data=scalability_data,
        task_counts=task_counts,
        n_vms=N_VMS,
    )

    # ==================================================================
    # Final summary
    # ==================================================================
    elapsed = time.time() - t_start
    print("\n▶ STEP 5/5  Final Summary")
    print("=" * 65)
    print(f"  Total pipeline time : {elapsed:.1f} seconds")
    print(f"  Training samples    : {N_TRAIN}")
    print(f"  Number of VMs       : {N_VMS}")
    print(f"  Model saved to      : dt_cloudsched_model.joblib")
    print(f"  Plots saved to      : plots/")
    print()
    print("  Scheduler Results:")
    print(f"  {'Scheduler':20s} {'ART(s)':>8s} {'CPU%':>6s} "
          f"{'MEM%':>6s} {'Viol%':>7s} {'Thr(t/s)':>9s}")
    print("  " + "-" * 56)
    for name, m in metrics.items():
        print(f"  {name:20s} {m.avg_response_time:8.3f} "
              f"{m.mean_cpu_util*100:6.1f} {m.mean_mem_util*100:6.1f} "
              f"{m.deadline_violation_rate*100:7.1f} {m.throughput:9.3f}")

    dt_m = metrics.get("DT-CloudSched")
    if dt_m:
        print(f"\n  DT-CloudSched inference latency: {dt_m.dt_inference_latency_ms:.4f} ms (mean)")

    print()
    print("  Generated plots:")
    for p in plot_paths:
        print(f"    • {p}")

    print()
    print("=" * 65)
    print("   DT-CloudSched pipeline completed successfully!")
    print("=" * 65)


if __name__ == "__main__":
    main()
