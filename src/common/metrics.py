"""Official MARIO MICCAI 2024 challenge evaluation metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

TASK1_CLASS_NAMES = {0: "Reduced", 1: "Stable", 2: "Worsened", 3: "Other"}
TASK2_CLASS_NAMES = {0: "Reduced", 1: "Stable", 2: "Increased"}


def specificity(
    class_ground_truth: Sequence[int] | np.ndarray,
    class_prediction: Sequence[int] | np.ndarray,
    labels: Sequence[int] | None = None,
) -> float:
    """Calculate macro-averaged per-class Specificity following the MARIO challenge definition.

    Args:
        class_ground_truth: Ground truth integer class labels.
        class_prediction: Predicted integer class labels.
        labels: Optional ordered list of class labels to index the confusion matrix.

    Returns:
        Macro-averaged specificity across classes.
    """
    eps = 1e-6
    cnf_matrix = confusion_matrix(class_ground_truth, class_prediction, labels=labels)

    fp = (cnf_matrix.sum(axis=0) - np.diag(cnf_matrix)).astype(float)
    fn = (cnf_matrix.sum(axis=1) - np.diag(cnf_matrix)).astype(float)
    tp = np.diag(cnf_matrix).astype(float)
    tn = (cnf_matrix.sum() - (fp + fn + tp)).astype(float)

    spe = tn / (tn + fp + eps)
    return float(spe.mean())


def compute_task_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    task: int,
    include_confusion_matrix: bool = False,
) -> dict[str, Any]:
    """Compute official MARIO evaluation metrics for Task 1 or Task 2.

    Task 1 metrics: F1_score (micro), Rk-correlation (MCC), Specificity, and Mean_metric.
    Task 2 metrics: F1_score (micro), Rk-correlation (MCC), Quadratic-weighted_Kappa,
    Specificity, and Mean_metric.
    """
    if task not in (1, 2):
        raise ValueError(f"Unsupported task '{task}'. Expected 1 or 2.")

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"Shape mismatch between y_true {y_true_arr.shape} and y_pred {y_pred_arr.shape}"
        )

    labels = [0, 1, 2, 3] if task == 1 else [0, 1, 2]
    f1 = float(f1_score(y_true_arr, y_pred_arr, average="micro"))
    rk_corr = float(matthews_corrcoef(y_true_arr, y_pred_arr))
    spec = specificity(y_true_arr, y_pred_arr, labels=labels)

    if task == 1:
        metrics: dict[str, Any] = {
            "F1_score": f1,
            "Rk-correlation": rk_corr,
            "Specificity": spec,
            "Mean_metric": float(np.mean([f1, rk_corr, spec])),
        }
    else:
        qw_kappa = float(cohen_kappa_score(y_true_arr, y_pred_arr, weights="quadratic"))
        metrics = {
            "F1_score": f1,
            "Rk-correlation": rk_corr,
            "Quadratic-weighted_Kappa": qw_kappa,
            "Specificity": spec,
            "Mean_metric": float(np.mean([f1, rk_corr, qw_kappa, spec])),
        }

    if include_confusion_matrix:
        cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
        class_names = TASK1_CLASS_NAMES if task == 1 else TASK2_CLASS_NAMES
        metrics["num_cases"] = int(len(y_true_arr))
        metrics["class_labels"] = {str(k): v for k, v in class_names.items()}
        metrics["confusion_matrix"] = cm.tolist()

    return metrics


def score_aggregates(df_solution: pd.DataFrame, df_prediction: pd.DataFrame) -> dict[str, float]:
    """Challenge-provided aggregate scoring function across all four metrics by ``case`` ID."""
    cols_prediction = df_prediction.columns
    assert "case" in cols_prediction, "Column 'case' not present inside prediction dataframe"
    assert "prediction" in cols_prediction, "Column 'prediction' not present inside prediction dataframe"
    assert "case" in df_solution.columns, "Column 'case' not present inside solution dataframe"
    assert "label" in df_solution.columns, "Column 'label' not present inside solution dataframe"

    assert len(df_solution) == len(df_prediction), (
        f"Dataframes must have the same length: {len(df_solution)} (solution) != {len(df_prediction)} (prediction)"
    )
    assert set(df_solution["case"].values) ^ set(df_prediction["case"].values) == set(), (
        "Dataframes must have the same unique case IDs"
    )

    df_merge = pd.merge(df_solution[["case", "label"]], df_prediction[["case", "prediction"]], on="case")
    solution_cases = df_merge["label"].astype(int).values
    prediction_cases = df_merge["prediction"].astype(int).values

    return {
        "F1_score": float(f1_score(solution_cases, prediction_cases, average="micro")),
        "Rk-correlation": float(matthews_corrcoef(solution_cases, prediction_cases)),
        "Quadratic-weighted_Kappa": float(
            cohen_kappa_score(solution_cases, prediction_cases, weights="quadratic")
        ),
        "Specificity": specificity(solution_cases, prediction_cases),
    }


def evaluate_predictions_df(
    df_solution: pd.DataFrame,
    df_prediction: pd.DataFrame,
    task: int,
    include_confusion_matrix: bool = True,
) -> dict[str, Any]:
    """Validate case-level alignment between ground truth and predictions and compute task metrics."""
    if "case" not in df_prediction.columns or "prediction" not in df_prediction.columns:
        raise ValueError("Prediction dataframe must contain 'case' and 'prediction' columns.")
    if "case" not in df_solution.columns or "label" not in df_solution.columns:
        raise ValueError("Solution dataframe must contain 'case' and 'label' columns.")
    if len(df_solution) != len(df_prediction):
        raise ValueError(
            f"Length mismatch: {len(df_solution)} ground-truth cases vs {len(df_prediction)} predictions."
        )
    if set(df_solution["case"].values) != set(df_prediction["case"].values):
        raise ValueError("Case ID mismatch between ground-truth metadata CSV and predictions CSV.")

    df_merge = pd.merge(
        df_solution[["case", "label"]],
        df_prediction[["case", "prediction"]],
        on="case",
        validate="one_to_one",
    )
    return compute_task_metrics(
        y_true=df_merge["label"].astype(int).values,
        y_pred=df_merge["prediction"].astype(int).values,
        task=task,
        include_confusion_matrix=include_confusion_matrix,
    )
