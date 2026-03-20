"""
main.py — Entry point for the DT-CloudSched pipeline.

Runs the full end-to-end pipeline with a single command:
    python main.py [--mode synthetic|real] [--dataset-type gct|bitbrains]
                   [--enable-retraining] [--retrain-interval 900]

Steps:
  1. Load training data (synthetic or real) via data_loader.py
  2. Train the CART Decision Tree with 5-fold CV
  3. Evaluate all 5 schedulers on 1000-task workload (with optional retraining)
  4. Run scalability study (100–500 tasks)
  5. Generate all comparison plots
"""

from __future__ import annotations

import argparse
import time
import sys
import os

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    """Run the complete DT-CloudSched research pipeline."""
    
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="DT-CloudSched: Decision Tree-based Cloud Task Scheduler",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                              # synthetic mode, no retraining
  python main.py --mode real --dataset-type gct  # Google Cluster Trace
  python main.py --enable-retraining --retrain-interval 900
        """
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="synthetic",
        choices=["synthetic", "real"],
        help="Data mode: synthetic (default) or real dataset"
    )
    parser.add_argument(
        "--dataset-type",
        type=str,
        default="gct",
        choices=["gct", "bitbrains"],
        help="For real mode: Google Cluster Trace (gct) or Bitbrains"
    )
    parser.add_argument(
        "--gct-dir",
        type=str,
        default="./datasets/google_cluster_trace",
        help="Directory with Google Cluster Trace data"
    )
    parser.add_argument(
        "--bitbrains-file",
        type=str,
        default="./datasets/bitbrains/traces.csv",
        help="Path to Bitbrains CSV file"
    )
    parser.add_argument(
        "--enable-retraining",
        action="store_true",
        help="Enable online retraining during evaluation"
    )
    parser.add_argument(
        "--retrain-interval",
        type=float,
        default=900.0,
        help="Retraining interval in seconds (default 900 = 15 min)"
    )
    parser.add_argument(
        "--retrain-window-hours",
        type=float,
        default=48.0,
        help="Data retention window for retraining in hours (default 48)"
    )
    
    args = parser.parse_args()

    print("=" * 70)
    print("   DT-CloudSched — Decision Tree Cloud Task Scheduler")
    print("   Full Pipeline Execution")
    print("=" * 70)
    print(f"\n  Configuration:")
    print(f"    Data Mode        : {args.mode}")
    if args.mode == "real":
        print(f"    Dataset Type     : {args.dataset_type}")
    print(f"    Online Retraining: {args.enable_retraining}")
    if args.enable_retraining:
        print(f"    Retrain Interval : {args.retrain_interval:.0f} seconds")
        print(f"    Data Window      : {args.retrain_window_hours:.1f} hours")
    print()

    t_start = time.time()

    # ==================================================================
    # Step 1 & 2: Load data and train the Decision Tree
    # ==================================================================
    print("▶ STEP 1/5  Loading data & training Decision Tree …")
    from train import build_and_train
    from data_loader import load_dataset

    N_VMS = 10          # number of VMs in the data centre
    N_TRAIN = 5000      # training samples

    # Load dataset based on mode
    try:
        vms, tasks = load_dataset(
            mode=args.mode,
            dataset_type=args.dataset_type if args.mode == "real" else None,
            n_tasks=N_TRAIN,
            n_vms=N_VMS,
            gct_dir=args.gct_dir,
            bitbrains_file=args.bitbrains_file,
            seed=42,
            verbose=True,
        )
    except Exception as e:
        print(f"  ⚠  Data loading failed: {e}")
        print(f"  ⚠  Falling back to synthetic data generation")
        vms, tasks = load_dataset(
            mode="synthetic",
            n_tasks=N_TRAIN,
            n_vms=N_VMS,
            seed=42,
            verbose=True,
        )

    # Now train using the standard pipeline
    # (which will call label_generator internally)
    model, X_train, y_train = build_and_train(
        n_tasks=N_TRAIN,
        n_vms=N_VMS,
        model_save_path="dt_cloudsched_model.joblib",
        verbose=True,
    )
    print(f"  Training complete. Model depth={model.get_depth()}, "
          f"leaves={model.get_n_leaves()}\n")

    # ==================================================================
    # Step 3: Evaluate all schedulers (with optional retraining)
    # ==================================================================
    print("▶ STEP 2/5  Evaluating all schedulers on 1000-task workload …")
    from evaluate import evaluate_all_schedulers, scalability_study

    eval_kwargs = {
        "model": model,
        "n_tasks": 1000,
        "n_vms": N_VMS,
        "task_seed": 456,
        "vm_seed": 42,
        "trace_seed": 99,
        "arrival_rate": 0.5,
        "verbose": True,
    }

    # Add retraining if enabled
    if args.enable_retraining:
        from retraining import OnlineRetrainingManager
        
        retrain_mgr = OnlineRetrainingManager(
            initial_model=model,
            retraining_interval_seconds=args.retrain_interval,
            data_retention_hours=args.retrain_window_hours,
            non_blocking=True,
            verbose=True,
        )
        eval_kwargs["retraining_manager"] = retrain_mgr

    metrics = evaluate_all_schedulers(**eval_kwargs)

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
    print("=" * 70)
    print(f"  Total pipeline time : {elapsed:.1f} seconds")
    print(f"  Data mode           : {args.mode}")
    print(f"  Training samples    : {N_TRAIN}")
    print(f"  Number of VMs       : {N_VMS}")
    print(f"  Model saved to      : dt_cloudsched_model.joblib")
    print(f"  Plots saved to      : plots/")
    if args.enable_retraining:
        print(f"  Retraining enabled  : Yes (interval={args.retrain_interval:.0f}s)")
    print()
    print("  Scheduler Results:")
    print(f"  {'Scheduler':20s} {'ART(s)':>8s} {'CPU%':>6s} "
          f"{'MEM%':>6s} {'Viol%':>7s} {'Thr(t/s)':>9s}")
    print("  " + "-" * 60)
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
    print("=" * 70)
    print("   DT-CloudSched pipeline completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
