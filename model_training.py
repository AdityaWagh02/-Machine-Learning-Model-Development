"""
model_training.py
─────────────────
Train multiple classifiers, compare them, and save the best one.
"""

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns


MODELS = {
    "Logistic Regression":    LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":          DecisionTreeClassifier(random_state=42),
    "Random Forest":          RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":      GradientBoostingClassifier(random_state=42),
    "SVM":                    SVC(probability=True, random_state=42),
}


def train_and_evaluate(X_train, X_test, y_train, y_test) -> dict:
    """
    Train every model in MODELS, print accuracy, and return a results dict.
    """
    results = {}
    print("\n── Model Comparison ───────────────────────────────")
    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc   = accuracy_score(y_test, preds)
        results[name] = {"model": model, "accuracy": acc, "predictions": preds}
        print(f"  {name:<28} Accuracy: {acc:.4f}")
    return results


def best_model(results: dict):
    """Return the name and fitted model with the highest accuracy."""
    best = max(results, key=lambda k: results[k]["accuracy"])
    print(f"\n[INFO] Best model: {best}  (accuracy={results[best]['accuracy']:.4f})")
    return best, results[best]["model"]


def detailed_report(model_name: str, model, X_test, y_test, label_encoder=None) -> None:
    """Print classification report and plot confusion matrix."""
    preds = model.predict(X_test)
    labels = label_encoder.classes_ if label_encoder else None

    print(f"\n── Classification Report — {model_name} ─────────────────")
    print(classification_report(y_test, preds, target_names=labels))

    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix — {model_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()
    print("[INFO] Confusion matrix saved → confusion_matrix.png")


def plot_accuracy_comparison(results: dict) -> None:
    """Bar chart comparing all model accuracies."""
    names = list(results.keys())
    accs  = [results[n]["accuracy"] for n in names]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, accs, color='steelblue', edgecolor='black')
    plt.bar_label(bars, fmt='%.4f', padding=3)
    plt.ylim(0, 1.1)
    plt.xticks(rotation=20, ha='right')
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    plt.show()
    print("[INFO] Accuracy chart saved → model_comparison.png")


def save_model(model, scaler, path_prefix: str = "best_model") -> None:
    """Persist the model and scaler to disk."""
    joblib.dump(model,  f"{path_prefix}.pkl")
    joblib.dump(scaler, f"{path_prefix}_scaler.pkl")
    print(f"[INFO] Model saved  → {path_prefix}.pkl")
    print(f"[INFO] Scaler saved → {path_prefix}_scaler.pkl")


def load_model(path_prefix: str = "best_model"):
    """Load a previously saved model and scaler."""
    model  = joblib.load(f"{path_prefix}.pkl")
    scaler = joblib.load(f"{path_prefix}_scaler.pkl")
    return model, scaler
