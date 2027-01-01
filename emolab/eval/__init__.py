"""Public API for Phase 9 Statistical Evaluation."""

from __future__ import annotations

from .aggregation import AggregatedResult, TrialFeatureAggregationResult, aggregate_features, aggregate_oof
from .contracts import FoldEvaluationRecord, ModelEvaluationBundle
from .engine import EvaluationEngine, EvaluationSummary
from .exceptions import (
    EvaluationError,
    IncompatibleComparisonError,
    InsufficientDataError,
    MetricValidationError,
    StatisticalValidityError,
)
from .metrics import ClassificationMetrics, compute_classification_metrics
from .statistics import (
    BootstrapCIResult,
    ErrorAnalysisReport,
    ModelComparisonResult,
    PermutationTestResult,
    analyze_errors,
    compare_models,
    group_bootstrap_ci,
    grouped_permutation_test,
)

__all__ = [
    "AggregatedResult",
    "TrialFeatureAggregationResult",
    "aggregate_features",
    "BootstrapCIResult",
    "ClassificationMetrics",
    "ErrorAnalysisReport",
    "EvaluationEngine",
    "EvaluationError",
    "EvaluationSummary",
    "FoldEvaluationRecord",
    "IncompatibleComparisonError",
    "InsufficientDataError",
    "MetricValidationError",
    "ModelComparisonResult",
    "ModelEvaluationBundle",
    "PermutationTestResult",
    "StatisticalValidityError",
    "aggregate_oof",
    "analyze_errors",
    "compare_models",
    "compute_classification_metrics",
    "group_bootstrap_ci",
    "grouped_permutation_test",
]
