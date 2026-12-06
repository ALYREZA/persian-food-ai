"""Dataset evaluation utilities for Persian Food AI recognition."""

from evaluation.schema import (
    AnnotationFile,
    ImageAnnotation,
    validate_annotation_file,
)
from evaluation.metrics import (
    compute_confusion_matrix,
    evaluate_prediction,
    f1_score,
    precision_recall,
    summarize_evaluations,
)

__all__ = [
    "AnnotationFile",
    "ImageAnnotation",
    "validate_annotation_file",
    "compute_confusion_matrix",
    "evaluate_prediction",
    "f1_score",
    "precision_recall",
    "summarize_evaluations",
]
