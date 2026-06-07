"""
prediction.py
─────────────
Load a saved model and make predictions on new data.
"""

import numpy as np
import pandas as pd
import joblib


def load_model(path_prefix: str = "best_model"):
    model  = joblib.load(f"{path_prefix}.pkl")
    scaler = joblib.load(f"{path_prefix}_scaler.pkl")
    print(f"[INFO] Model and scaler loaded from '{path_prefix}.*'")
    return model, scaler


def predict_single(model, scaler, feature_values: list) -> tuple:
    """
    Predict the class for a single sample.

    Parameters
    ----------
    feature_values : list
        Raw (unscaled) feature values in the same order used during training.

    Returns
    -------
    (predicted_class, probability_array)
    """
    sample = np.array(feature_values).reshape(1, -1)
    sample_scaled = scaler.transform(sample)
    pred  = model.predict(sample_scaled)[0]
    proba = model.predict_proba(sample_scaled)[0] if hasattr(model, "predict_proba") else None
    return pred, proba


def predict_batch(model, scaler, df: pd.DataFrame) -> pd.Series:
    """
    Predict classes for an entire DataFrame.

    Returns a Series of predictions aligned with df's index.
    """
    scaled = scaler.transform(df.values)
    return pd.Series(model.predict(scaled), index=df.index, name="prediction")


# ─── Demo ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Iris demo — load a model trained by main.py and predict on some samples
    try:
        model, scaler = load_model()
        sample = [5.1, 3.5, 1.4, 0.2]   # typical Iris-setosa measurements
        pred, proba = predict_single(model, scaler, sample)
        print(f"\nSample features : {sample}")
        print(f"Predicted class : {pred}")
        if proba is not None:
            print(f"Class probabilities: {[f'{p:.3f}' for p in proba]}")
    except FileNotFoundError:
        print("[WARN] No saved model found. Run main.py first to train a model.")
