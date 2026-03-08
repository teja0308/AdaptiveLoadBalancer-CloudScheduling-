"""
train.py — Decision Tree training, cross-validation, and model persistence.

Trains a CART DecisionTreeClassifier on the labelled dataset produced by
label_generator.py.  Reports 5-fold CV accuracy, prints feature importances,
and saves the trained model via joblib.
"""

from __future__ import annotations

import os
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
import joblib

from label_generator import generate_labels
from features import feature_names


# ======================================================================
# Training pipeline
# ======================================================================

def train_decision_tree(
    X: np.ndarray,
    y: np.ndarray,
    n_vms: int = 10,
    max_depth: int = 10,
    min_samples_leaf: int = 15,
    min_impurity_decrease: float = 0.001,
    criterion: str = "gini",
    cv_folds: int = 5,
    model_save_path: str = "dt_cloudsched_model.joblib",
    verbose: bool = True,
) -> DecisionTreeClassifier:
    """Train a CART Decision Tree and evaluate with cross-validation.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray, shape (n_samples,)
    n_vms : int
        Number of VMs (used only for feature-name generation).
    max_depth, min_samples_leaf, min_impurity_decrease, criterion
        Hyperparameters for the DecisionTreeClassifier.
    cv_folds : int
        Number of folds for cross-validation.
    model_save_path : str
        File path to save the trained model.

    Returns
    -------
    DecisionTreeClassifier
        The fitted model.
    """
    if verbose:
        print(f"\n{'='*60}")
        print("  DT-CloudSched — Decision Tree Training")
        print(f"{'='*60}")
        print(f"  Samples : {X.shape[0]}")
        print(f"  Features: {X.shape[1]}")
        n_classes = len(np.unique(y))
        print(f"  Classes : {n_classes}")
        print(f"  Hyperparameters:")
        print(f"    max_depth            = {max_depth}")
        print(f"    min_samples_leaf     = {min_samples_leaf}")
        print(f"    min_impurity_decrease = {min_impurity_decrease}")
        print(f"    criterion            = {criterion}")
        print()

    # --- Build classifier ---
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_impurity_decrease=min_impurity_decrease,
        criterion=criterion,
        random_state=42,
    )

    # --- 5-fold cross-validation ---
    if verbose:
        print(f"  Running {cv_folds}-fold cross-validation …")
    cv_scores = cross_val_score(clf, X, y, cv=cv_folds, scoring="accuracy")
    if verbose:
        print(f"  CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"  Per-fold   : {[round(s, 4) for s in cv_scores]}")
        print()

    # --- Fit on full dataset ---
    clf.fit(X, y)
    train_acc = clf.score(X, y)
    if verbose:
        print(f"  Full-data training accuracy: {train_acc:.4f}")
        print(f"  Tree depth  : {clf.get_depth()}")
        print(f"  Tree leaves : {clf.get_n_leaves()}")
        print()

    # --- Feature importances ---
    names = feature_names(n_vms)
    importances = clf.feature_importances_

    if verbose:
        print("  Top-15 feature importances:")
        ranked = sorted(
            zip(names, importances), key=lambda x: x[1], reverse=True
        )
        for name, imp in ranked[:15]:
            bar = "█" * int(imp * 100)
            print(f"    {name:25s}  {imp:.4f}  {bar}")
        print()

    # --- Save model ---
    joblib.dump(clf, model_save_path)
    if verbose:
        print(f"  Model saved to: {os.path.abspath(model_save_path)}")
        print(f"{'='*60}\n")

    return clf


# ======================================================================
# Convenience: generate data + train in one call
# ======================================================================

def build_and_train(
    n_tasks: int = 5000,
    n_vms: int = 10,
    model_save_path: str = "dt_cloudsched_model.joblib",
    verbose: bool = True,
) -> tuple[DecisionTreeClassifier, np.ndarray, np.ndarray]:
    """End-to-end: generate labels then train the DT.

    Returns (model, X, y).
    """
    if verbose:
        print("\n▸ Generating training data …")
    X, y = generate_labels(n_tasks=n_tasks, n_vms=n_vms, verbose=verbose)

    clf = train_decision_tree(
        X, y, n_vms=n_vms, model_save_path=model_save_path, verbose=verbose
    )
    return clf, X, y


# ======================================================================
# Quick self-test
# ======================================================================

if __name__ == "__main__":
    clf, X, y = build_and_train(n_tasks=1000, n_vms=5, verbose=True)
    print(f"Model classes: {clf.classes_}")
    print("train.py self-test passed ✓")
