import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def clean_data(df: pd.DataFrame, drop_cols=None, missing_strategy: str = "Drop rows") -> pd.DataFrame:
    """Drop unwanted columns and handle missing values."""
    cleaned = df.copy()

    if drop_cols:
        cleaned = cleaned.drop(columns=drop_cols, errors="ignore")

    if missing_strategy == "Drop rows":
        cleaned = cleaned.dropna()
    elif missing_strategy == "Fill with 0":
        cleaned = cleaned.fillna(0)
    elif missing_strategy == "Fill numeric with mean, text with mode":
        for col in cleaned.columns:
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                fill_val = cleaned[col].mean()
                cleaned[col] = cleaned[col].fillna(0 if pd.isna(fill_val) else fill_val)
            else:
                mode_vals = cleaned[col].mode()
                fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)

    return cleaned.reset_index(drop=True)


def detect_task_type(series: pd.Series) -> str:
    """Guess whether a target column is Classification or Regression."""
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return "Classification"
    if series.nunique() <= 10:
        return "Classification"
    return "Regression"


def prepare_features(df: pd.DataFrame, target_col: str):
    """
    Separate X and y, one-hot encode categorical features,
    and collect metadata so Streamlit can build the live prediction form.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    X_raw = df.drop(columns=[target_col])
    y = df[target_col]

    if X_raw.shape[1] == 0:
        raise ValueError("Dataset must have at least one feature column besides the target.")
    if len(df) < 5:
        raise ValueError("Dataset has too few rows after cleaning (need at least 5).")

    # Store original column info so Tab 4 knows whether to draw a number input or dropdown
    raw_feature_info = {}
    for col in X_raw.columns:
        if pd.api.types.is_numeric_dtype(X_raw[col]) and not pd.api.types.is_bool_dtype(X_raw[col]):
            raw_feature_info[col] = {
                "type": "numeric",
                "min": float(X_raw[col].min()),
                "max": float(X_raw[col].max()),
                "default": float(X_raw[col].median()),
            }
        else:
            options = sorted(X_raw[col].astype(str).unique().tolist())
            raw_feature_info[col] = {
                "type": "categorical",
                "options": options,
                "default": options[0] if options else "",
            }

    X_encoded = pd.get_dummies(X_raw, drop_first=True)
    feature_columns = X_encoded.columns.tolist()

    return X_encoded, y, feature_columns, raw_feature_info


def encode_single_input(input_dict: dict, feature_columns: list) -> pd.DataFrame:
    """
    Convert a single user input dictionary from Streamlit into a 1-row DataFrame
    whose columns match the exact columns the model was trained on.
    """
    input_df = pd.DataFrame([input_dict])
    # Do NOT use drop_first=True on a 1-row DataFrame, or single categories vanish
    encoded = pd.get_dummies(input_df, drop_first=False)
    return encoded.reindex(columns=feature_columns, fill_value=0)


def train_regression_models(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, degree: int = 2):
    """Train and compare Linear Regression vs. Polynomial Regression."""
    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Regression requires a numeric target column.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)
    linear_pred = linear_model.predict(X_test)

    poly_model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("model", LinearRegression()),
    ])
    poly_model.fit(X_train, y_train)
    poly_pred = poly_model.predict(X_test)

    return {
        "Linear Regression": {
            "model": linear_model,
            "r2": float(r2_score(y_test, linear_pred)),
            "mse": float(mean_squared_error(y_test, linear_pred)),
            "y_test": y_test,
            "y_pred": linear_pred,
        },
        f"Polynomial Regression (deg={degree})": {
            "model": poly_model,
            "r2": float(r2_score(y_test, poly_pred)),
            "mse": float(mean_squared_error(y_test, poly_pred)),
            "y_test": y_test,
            "y_pred": poly_pred,
        },
    }


def train_classification_models(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, max_depth: int = 5):
    """Train and compare Logistic Regression vs. Decision Tree Classifier."""
    if y.nunique() < 2:
        raise ValueError("Classification requires at least 2 unique classes in the target column.")

    # Only stratify if every class has at least 2 samples
    stratify_arg = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify_arg
    )

    # Pipeline scales features before LogisticRegression so mixed-scale columns work well
    log_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    log_model.fit(X_train, y_train)
    log_pred = log_model.predict(X_test)

    tree_model = DecisionTreeClassifier(criterion="gini", max_depth=max_depth, random_state=42)
    tree_model.fit(X_train, y_train)
    tree_pred = tree_model.predict(X_test)

    labels = sorted(y.unique().tolist())

    return {
        "Logistic Regression": {
            "model": log_model,
            "accuracy": float(accuracy_score(y_test, log_pred)),
            "report": classification_report(y_test, log_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, log_pred, labels=labels),
            "labels": labels,
            "y_test": y_test,
            "y_pred": log_pred,
        },
        f"Decision Tree (depth={max_depth})": {
            "model": tree_model,
            "accuracy": float(accuracy_score(y_test, tree_pred)),
            "report": classification_report(y_test, tree_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, tree_pred, labels=labels),
            "labels": labels,
            "y_test": y_test,
            "y_pred": tree_pred,
        },
    }