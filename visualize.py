"""
visualize.py — Matplotlib plots for DT-CloudSched evaluation results.

Generates:
  1. Bar chart — Average Response Time (ART) across schedulers
  2. Bar chart — CPU and Memory utilisation
  3. Line plot — Response time vs concurrent task load (scalability)
  4. Bar chart — Decision Tree feature importances (top-20)
  5. Decision Tree structure (max_depth=4 for visibility)
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

from evaluate import SchedulerMetrics
from features import feature_names


# ======================================================================
# Colour palette
# ======================================================================
_COLOURS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]
_OUTPUT_DIR = "plots"


def _ensure_dir() -> None:
    os.makedirs(_OUTPUT_DIR, exist_ok=True)


# ======================================================================
# 1. Average Response Time comparison
# ======================================================================

def plot_art_comparison(metrics: dict[str, SchedulerMetrics]) -> str:
    """Bar chart of Average Response Time across schedulers."""
    _ensure_dir()
    names = list(metrics.keys())
    arts = [metrics[n].avg_response_time for n in names]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, arts, color=_COLOURS[:len(names)], edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Average Response Time (s)", fontsize=12)
    ax.set_title("Average Response Time — Scheduler Comparison", fontsize=14, fontweight="bold")
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=10)

    # Value labels on bars
    for bar, val in zip(bars, arts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01 * max(arts),
                f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = os.path.join(_OUTPUT_DIR, "art_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================================================================
# 2. CPU and Memory utilisation
# ======================================================================

def plot_utilisation(metrics: dict[str, SchedulerMetrics]) -> str:
    """Grouped bar chart of CPU and memory utilisation."""
    _ensure_dir()
    names = list(metrics.keys())
    cpus = [metrics[n].mean_cpu_util * 100 for n in names]
    mems = [metrics[n].mean_mem_util * 100 for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, cpus, width, label="CPU Util (%)", color="#4C72B0", edgecolor="black", linewidth=0.5)
    ax.bar(x + width / 2, mems, width, label="Mem Util (%)", color="#55A868", edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Utilisation (%)", fontsize=12)
    ax.set_title("VM CPU & Memory Utilisation — Scheduler Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    path = os.path.join(_OUTPUT_DIR, "utilisation_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================================================================
# 3. Scalability — Response time vs task load
# ======================================================================

def plot_scalability(
    scalability_data: dict[str, list[float]],
    task_counts: list[int],
) -> str:
    """Line plot of ART vs increasing task count."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(9, 5))

    markers = ["o", "s", "^", "D", "v"]
    for i, (name, arts) in enumerate(scalability_data.items()):
        ax.plot(task_counts, arts, marker=markers[i % len(markers)],
                label=name, linewidth=2, markersize=7)

    ax.set_xlabel("Number of Tasks", fontsize=12)
    ax.set_ylabel("Average Response Time (s)", fontsize=12)
    ax.set_title("Scalability — Response Time vs Task Load", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(_OUTPUT_DIR, "scalability.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================================================================
# 4. Feature importance
# ======================================================================

def plot_feature_importance(model: DecisionTreeClassifier, n_vms: int = 10, top_k: int = 20) -> str:
    """Horizontal bar chart of the top-K most important features."""
    _ensure_dir()
    names = feature_names(n_vms)
    importances = model.feature_importances_

    # Sort descending
    idx = np.argsort(importances)[::-1][:top_k]
    top_names = [names[i] for i in idx]
    top_vals = importances[idx]

    fig, ax = plt.subplots(figsize=(9, 7))
    y_pos = np.arange(len(top_names))
    ax.barh(y_pos, top_vals, color="#8172B2", edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance (Gini)", fontsize=12)
    ax.set_title(f"Top-{top_k} Decision Tree Feature Importances", fontsize=14, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(_OUTPUT_DIR, "feature_importance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================================================================
# 5. Decision Tree structure
# ======================================================================

def plot_tree_structure(model: DecisionTreeClassifier, n_vms: int = 10, max_plot_depth: int = 4) -> str:
    """Render the Decision Tree structure (limited depth for readability)."""
    _ensure_dir()
    names = feature_names(n_vms)

    fig, ax = plt.subplots(figsize=(28, 12))
    plot_tree(
        model,
        max_depth=max_plot_depth,
        feature_names=names,
        class_names=[f"VM{i}" for i in range(len(model.classes_))],
        filled=True,
        rounded=True,
        fontsize=7,
        ax=ax,
    )
    ax.set_title("DT-CloudSched Decision Tree (depth ≤ 4)", fontsize=16, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(_OUTPUT_DIR, "decision_tree.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ======================================================================
# 6. Deadline violation comparison
# ======================================================================

def plot_deadline_violations(metrics: dict[str, SchedulerMetrics]) -> str:
    """Bar chart of deadline violation rate across schedulers."""
    _ensure_dir()
    names = list(metrics.keys())
    violations = [metrics[n].deadline_violation_rate * 100 for n in names]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, violations, color=_COLOURS[:len(names)], edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Deadline Violation Rate (%)", fontsize=12)
    ax.set_title("Deadline Violations — Scheduler Comparison", fontsize=14, fontweight="bold")
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=10)

    for bar, val in zip(bars, violations):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = os.path.join(_OUTPUT_DIR, "deadline_violations.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================================================================
# Master: generate all plots
# ======================================================================

def generate_all_plots(
    metrics: dict[str, SchedulerMetrics],
    model: DecisionTreeClassifier,
    scalability_data: dict[str, list[float]],
    task_counts: list[int],
    n_vms: int = 10,
) -> list[str]:
    """Generate every plot and return list of saved file paths."""
    paths: list[str] = []
    print("\n  Generating plots …")

    p = plot_art_comparison(metrics)
    print(f"    ✓ {p}")
    paths.append(p)

    p = plot_utilisation(metrics)
    print(f"    ✓ {p}")
    paths.append(p)

    p = plot_scalability(scalability_data, task_counts)
    print(f"    ✓ {p}")
    paths.append(p)

    p = plot_feature_importance(model, n_vms=n_vms)
    print(f"    ✓ {p}")
    paths.append(p)

    p = plot_tree_structure(model, n_vms=n_vms)
    print(f"    ✓ {p}")
    paths.append(p)

    p = plot_deadline_violations(metrics)
    print(f"    ✓ {p}")
    paths.append(p)

    print(f"  All plots saved to '{_OUTPUT_DIR}/' directory.\n")
    return paths


# ======================================================================
# Quick self-test
# ======================================================================

if __name__ == "__main__":
    from evaluate import SchedulerMetrics

    # Dummy data for testing
    dummy = {
        "RR": SchedulerMetrics("RR", avg_response_time=5.2, mean_cpu_util=0.45, mean_mem_util=0.40, deadline_violation_rate=0.15),
        "FCFS": SchedulerMetrics("FCFS", avg_response_time=6.1, mean_cpu_util=0.38, mean_mem_util=0.35, deadline_violation_rate=0.22),
        "DT": SchedulerMetrics("DT", avg_response_time=3.8, mean_cpu_util=0.62, mean_mem_util=0.55, deadline_violation_rate=0.08),
    }
    from sklearn.tree import DecisionTreeClassifier
    X = np.random.rand(200, 4 + 8 * 5 + 4)
    y = np.random.randint(0, 5, 200)
    clf = DecisionTreeClassifier(max_depth=5, random_state=42).fit(X, y)

    plot_art_comparison(dummy)
    plot_feature_importance(clf, n_vms=5)
    print("visualize.py self-test passed ✓")
