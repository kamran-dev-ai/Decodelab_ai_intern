# Project 2 — Data Classification Using AI

**DecodeLabs Industrial Training Kit | Batch 2026**

## Goal
Build a basic supervised-learning **classification model** using a small dataset
(the classic **Iris** benchmark) and the **K-Nearest Neighbors (KNN)** algorithm.

## Pipeline (IPO Framework)
| Stage | What happens |
|-------|--------------|
| **INPUT** | Load the Iris dataset (150 samples, 4 features, 3 classes) + **Feature Scaling** with `StandardScaler` |
| **PROCESS** | **Train/Test Split** (80% / 20%, shuffled & stratified) + **KNN** algorithm |
| **OUTPUT** | **Accuracy**, **Confusion Matrix**, **F1 Score**, and a full classification report |

## Key Concepts Demonstrated
- **Supervised learning basics** — the machine learns patterns from labelled history.
- **Feature scaling (The Gatekeeper Rule)** — distance-based KNN needs balanced features.
- **Structural integrity** — shuffle before splitting to remove order bias.
- **Tuning K (The Elbow Method)** — avoid overfitting (K too small) and underfitting (K too large).
- **Output validation** — accuracy alone can be a *mirage*, so we also report the confusion matrix and F1 score.

## How to Run
```bash
pip install -r requirements.txt
python iris_classification.py
```

## Output
- Console report: dataset overview, split sizes, best K, accuracy, F1, confusion matrix, classification report.
- `elbow_method.png` — error rate vs K (optimal K highlighted).
- `confusion_matrix.png` — heatmap of predictions vs actual classes.

## Expected Result
KNN typically reaches **~96–100% accuracy** on the Iris test set because the
three species are well separated by petal/sepal measurements.
