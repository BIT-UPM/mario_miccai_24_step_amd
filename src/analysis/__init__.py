"""Probability, calibration, TTA uncertainty, and error-analysis modules for MARIO models."""

from .calibration import compute_calibration_metrics
from .diagnostics import (
    compute_clustering_analysis,
    compute_confusion_pair_profiles,
    compute_metadata_stratification,
    compute_per_class_metrics,
    extract_prominent_errors,
)
from .tta import TTAConfig, run_task1_tta_inference, run_task2_tta_inference
from .uncertainty import (
    compute_case_uncertainty_metrics,
    compute_error_detection_metrics,
    compute_selective_classification,
    summarize_uncertainty_by_correctness,
)

__all__ = [
    "TTAConfig",
    "compute_calibration_metrics",
    "compute_case_uncertainty_metrics",
    "compute_clustering_analysis",
    "compute_confusion_pair_profiles",
    "compute_error_detection_metrics",
    "compute_metadata_stratification",
    "compute_per_class_metrics",
    "compute_selective_classification",
    "extract_prominent_errors",
    "run_task1_tta_inference",
    "run_task2_tta_inference",
    "summarize_uncertainty_by_correctness",
]
