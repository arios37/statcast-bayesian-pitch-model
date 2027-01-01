"""
ML baseline models for pitch-level expected run value.

Linear regression, random forest and gradient boosting, to see how much of a
pitch's run value the features can predict at all.

Read the cross-validated columns. The in-sample ones flatter the tree models,
which can memorize noise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate

logger = logging.getLogger(__name__)

# Features used by all baseline models
FEATURE_COLS = [
    "release_speed",
    "pfx_x",
    "pfx_z",
    "plate_x",
    "plate_z",
    "count_leverage",
    "platoon_adv",
    "stuff_composite",
    "total_movement",
]

TARGET_COL = "delta_run_exp"


@dataclass
class BaselineResult:
    """Container for baseline model evaluation results."""

    name: str
    rmse: float
    mae: float
    r2: float
    cv_rmse_mean: float
    cv_rmse_std: float
    cv_r2_mean: float
    feature_importance: dict[str, float] | None = None


def _get_feature_matrix(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract X, y arrays from the dataframe."""
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    available = [c for c in feature_cols if c in df.columns]
    if len(available) < len(feature_cols):
        missing = set(feature_cols) - set(available)
        logger.warning("Missing features: %s", missing)

    features = df[available].values
    target = df[TARGET_COL].values
    return features, target, available


def _evaluate(name: str, model, df: pd.DataFrame, cv_folds: int) -> BaselineResult:
    """Fit on everything for the in-sample numbers, then cross-validate."""
    features, target, cols = _get_feature_matrix(df)
    model.fit(features, target)
    y_pred = model.predict(features)

    cv = cross_validate(
        model, features, target, cv=cv_folds,
        scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
    )
    weights = model.coef_ if hasattr(model, "coef_") else model.feature_importances_

    result = BaselineResult(
        name=name,
        rmse=float(np.sqrt(mean_squared_error(target, y_pred))),
        mae=float(mean_absolute_error(target, y_pred)),
        r2=float(r2_score(target, y_pred)),
        cv_rmse_mean=float(-cv["test_rmse"].mean()),
        cv_rmse_std=float(cv["test_rmse"].std()),
        cv_r2_mean=float(cv["test_r2"].mean()),
        feature_importance=dict(zip(cols, weights, strict=True)),
    )
    logger.info(
        "%s: R2=%.4f in sample, %.4f cross-validated", name, result.r2, result.cv_r2_mean
    )
    return result


def fit_linear_regression(df: pd.DataFrame, cv_folds: int = 5) -> BaselineResult:
    """OLS. Straight lines only, so it can't see a strike zone."""
    return _evaluate("Linear Regression", LinearRegression(), df, cv_folds)


def fit_random_forest(
    df: pd.DataFrame,
    cv_folds: int = 5,
    n_estimators: int = 200,
    max_depth: int = 12,
    random_state: int = 42,
) -> BaselineResult:
    """Random forest. Handles curves and interactions."""
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    return _evaluate("Random Forest", model, df, cv_folds)


def fit_gradient_boosting(
    df: pd.DataFrame,
    cv_folds: int = 5,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    random_state: int = 42,
) -> BaselineResult:
    """Gradient boosting from scikit-learn."""
    model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
    )
    return _evaluate("Gradient Boosting", model, df, cv_folds)


def run_all_baselines(
    df: pd.DataFrame,
    cv_folds: int = 5,
) -> pd.DataFrame:
    """
    Run all baseline models and return a comparison table.
    """
    results = [
        fit_linear_regression(df, cv_folds=cv_folds),
        fit_random_forest(df, cv_folds=cv_folds),
        fit_gradient_boosting(df, cv_folds=cv_folds),
    ]

    comparison = pd.DataFrame([
        {
            "Model": r.name,
            "RMSE": r.rmse,
            "MAE": r.mae,
            "R-squared": r.r2,
            "CV RMSE (mean)": r.cv_rmse_mean,
            "CV RMSE (std)": r.cv_rmse_std,
            "CV R-squared": r.cv_r2_mean,
        }
        for r in results
    ])

    return comparison
