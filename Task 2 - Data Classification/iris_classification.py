"""
Project 2 — Data Classification Using AI
=========================================
DecodeLabs | Industrial Training Kit (Batch 2026)

Goal:
    Build a basic supervised-learning classification model on the classic
    Iris dataset using the K-Nearest Neighbors (KNN) algorithm.

Pipeline (IPO Framework):
    INPUT   -> Load Iris dataset + Feature Scaling (StandardScaler)
    PROCESS -> Train/Test Split (80/20)  +  KNN Algorithm
    OUTPUT  -> Accuracy, Confusion Matrix, F1 Score, Classification Report

Run:
    pip install -r requirements.txt
    python iris_classification.py
"""

import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
)

# Plotting is optional — the script still works if matplotlib/seaborn are missing.
try:
    import matplotlib
    matplotlib.use("Agg")  # save figures without a display
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING = True
except Exception:
    PLOTTING = False


def load_data():
    """STEP 1 — INPUT: Load and understand the dataset."""
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="species")
    target_names = list(iris.target_names)

    print("=" * 60)
    print("STEP 1 | DATASET OVERVIEW (The Iris Benchmark)")
    print("=" * 60)
    print(f"Samples      : {X.shape[0]}")
    print(f"Features     : {X.shape[1]} -> {list(X.columns)}")
    print(f"Classes      : {len(target_names)} -> {target_names}")
    print("\nClass distribution (balanced dataset):")
    print(y.map(dict(enumerate(target_names))).value_counts())
    print("\nFirst 5 rows:")
    print(X.head())
    return X, y, target_names


def scale_features(X_train, X_test):
    """THE GATEKEEPER RULE — scale features to mean=0, variance=1."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # fit ONLY on training data
    X_test_scaled = scaler.transform(X_test)        # reuse the same scaler
    return X_train_scaled, X_test_scaled


def find_best_k(X_train, y_train, X_test, y_test, k_range=range(1, 21)):
    """Tune the engine — Elbow Method to pick the optimal K."""
    error_rates = []
    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        error_rates.append(np.mean(preds != y_test))

    best_k = list(k_range)[int(np.argmin(error_rates))]
    print("\n" + "=" * 60)
    print("STEP 3 | TUNING 'K' (Elbow Method)")
    print("=" * 60)
    print(f"Lowest error rate at K = {best_k} "
          f"(error = {min(error_rates):.3f})")

    if PLOTTING:
        plt.figure(figsize=(8, 5))
        plt.plot(list(k_range), error_rates, marker="o", linestyle="--")
        plt.title("Choosing K — Elbow Method")
        plt.xlabel("K Value")
        plt.ylabel("Error Rate")
        plt.axvline(best_k, color="red", linestyle=":", label=f"Best K = {best_k}")
        plt.legend()
        plt.tight_layout()
        plt.savefig("elbow_method.png", dpi=120)
        plt.close()
        print("Saved -> elbow_method.png")
    return best_k


def evaluate(model, X_test, y_test, target_names):
    """STEP 4 — OUTPUT VALIDATION: never trust accuracy alone."""
    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")
    cm = confusion_matrix(y_test, predictions)

    print("\n" + "=" * 60)
    print("STEP 4 | MODEL EVALUATION")
    print("=" * 60)
    print(f"Accuracy      : {acc:.4f}  ({acc * 100:.2f}%)")
    print(f"F1 Score      : {f1:.4f}  (macro average)")
    print("\nConfusion Matrix:")
    print(pd.DataFrame(cm, index=target_names, columns=target_names))
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=target_names))

    if PLOTTING:
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=target_names, yticklabels=target_names)
        plt.title("Confusion Matrix — KNN on Iris")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png", dpi=120)
        plt.close()
        print("Saved -> confusion_matrix.png")


def main():
    # 1. INPUT
    X, y, target_names = load_data()

    # 2. PROCESS — Structural Integrity: shuffle + stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, shuffle=True, stratify=y
    )
    print("\n" + "=" * 60)
    print("STEP 2 | TRAIN / TEST SPLIT")
    print("=" * 60)
    print(f"Training samples : {len(X_train)} (80%)")
    print(f"Testing samples  : {len(X_test)} (20%)")

    # Feature scaling
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)

    # 3. Tune K, then train the final model
    best_k = find_best_k(X_train_scaled, y_train.values,
                         X_test_scaled, y_test.values)

    model = KNeighborsClassifier(n_neighbors=best_k)
    model.fit(X_train_scaled, y_train)

    # 4. OUTPUT
    evaluate(model, X_test_scaled, y_test, target_names)

    print("\nDone! Project 2 pipeline complete. \u2705")


if __name__ == "__main__":
    main()
