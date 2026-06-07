"""
main.py
───────
End-to-end ML pipeline:
  1. Load & explore data
  2. Preprocess (clean, encode, scale)
  3. Train & compare models
  4. Detailed report for best model
  5. Save best model to disk
  6. Demo prediction

Run:
    python main.py
"""

from sklearn.datasets import load_iris
import pandas as pd

from data_preprocessing import explore_data, handle_missing_values, encode_categorical, split_and_scale
from model_training import train_and_evaluate, best_model, detailed_report, plot_accuracy_comparison, save_model
from prediction import predict_single, load_model


def main():
    # ── 1. Load data ──────────────────────────────────────────────────────────
    # Using the built-in Iris dataset as a default.
    # Replace this block to load your own CSV:
    #   df = pd.read_csv("your_dataset.csv")
    iris       = load_iris(as_frame=True)
    df         = iris.frame
    target_col = "target"
    print("[INFO] Using built-in Iris dataset.")

    # ── 2. Explore ────────────────────────────────────────────────────────────
    explore_data(df)

    # ── 3. Preprocess ─────────────────────────────────────────────────────────
    df         = handle_missing_values(df)
    df, le     = encode_categorical(df, target_col)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df, target_col)

    # ── 4. Train & compare ────────────────────────────────────────────────────
    results    = train_and_evaluate(X_train, X_test, y_train, y_test)
    plot_accuracy_comparison(results)

    # ── 5. Best model report ──────────────────────────────────────────────────
    name, model = best_model(results)
    detailed_report(name, model, X_test, y_test, label_encoder=le)

    # ── 6. Save ───────────────────────────────────────────────────────────────
    save_model(model, scaler)

    # ── 7. Demo prediction ────────────────────────────────────────────────────
    print("\n── Demo Prediction ─────────────────────────────────")
    sample = [5.1, 3.5, 1.4, 0.2]
    pred, proba = predict_single(model, scaler, sample)
    label = le.inverse_transform([pred])[0] if le else pred
    print(f"Input features  : {sample}")
    print(f"Predicted class : {label}")
    if proba is not None:
        print(f"Probabilities   : {[f'{p:.3f}' for p in proba]}")


if __name__ == "__main__":
    main()
