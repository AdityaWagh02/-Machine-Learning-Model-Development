"""
data_preprocessing.py
─────────────────────
Handles loading, cleaning, and transforming raw data
before it is fed into the ML model.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_data(filepath: str) -> pd.DataFrame:
    """Load a CSV dataset from disk."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print a quick statistical summary of the dataset."""
    print("\n── Shape ──────────────────────────")
    print(df.shape)
    print("\n── Data Types ─────────────────────")
    print(df.dtypes)
    print("\n── Missing Values ─────────────────")
    print(df.isnull().sum())
    print("\n── Statistical Summary ─────────────")
    print(df.describe())


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values:
    - Numeric columns  → median
    - Categorical cols → mode (most frequent)
    """
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        if df[col].dtype in [np.float64, np.int64]:
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)
    print("[INFO] Missing values handled.")
    return df


def encode_categorical(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, LabelEncoder | None]:
    """
    Label-encode the target column if it is categorical.
    Returns the modified DataFrame and the fitted encoder (or None).
    """
    le = None
    if df[target_col].dtype == object:
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col])
        print(f"[INFO] Encoded target '{target_col}': {list(le.classes_)}")

    # One-hot encode remaining object columns
    obj_cols = df.select_dtypes(include='object').columns.tolist()
    if obj_cols:
        df = pd.get_dummies(df, columns=obj_cols, drop_first=True)
        print(f"[INFO] One-hot encoded columns: {obj_cols}")

    return df, le


def split_and_scale(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Split into train / test sets and apply StandardScaler to features.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"[INFO] Train size: {X_train.shape}, Test size: {X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler
