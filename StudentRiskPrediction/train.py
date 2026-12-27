"""Run the day-35 OULAD experiment, with optional model selection from scratch."""

from __future__ import annotations

import argparse
import json
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import DEFAULT_RAW_DATA_DIR, build_modeling_table

try:
    from catboost import CatBoostClassifier
except ImportError:  # CatBoost remains optional for package imports.
    CatBoostClassifier = None


RANDOM_STATE = 42
TARGET_COLUMN = "at_risk"
METADATA_COLUMNS = ["id_student", "code_presentation"]
DEFAULT_TEST_SIZE = 0.20
DEFAULT_CV_FOLDS = 3

SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "neg_brier": "neg_brier_score",
}


class CloneableCatBoostClassifier(ClassifierMixin, BaseEstimator):
    """CatBoost wrapper that can be cloned safely by scikit-learn.

    CatBoost copies ``cat_features`` when it is passed to the constructor. That
    conflicts with the strict constructor check in ``sklearn.clone``. Deriving
    the categorical columns inside ``fit`` avoids that problem and keeps the
    estimator compatible with cross-validation and parameter search.
    """

    def __init__(
        self,
        iterations: int = 300,
        depth: int = 6,
        learning_rate: float = 0.05,
        l2_leaf_reg: float = 3.0,
        random_strength: float = 1.0,
    ) -> None:
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series | np.ndarray,
    ) -> "CloneableCatBoostClassifier":
        if CatBoostClassifier is None:
            raise ImportError(
                "CatBoost is not installed. Run: python -m pip install catboost"
            )
        if not isinstance(features, pd.DataFrame):
            raise TypeError("CatBoost expects a pandas DataFrame with named columns.")

        categorical_features = features.select_dtypes(exclude="number").columns.tolist()
        self.model_ = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            random_strength=self.random_strength,
            loss_function="Logloss",
            eval_metric="AUC",
            cat_features=categorical_features,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
            random_seed=RANDOM_STATE,
        )
        self.model_.fit(features, target)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = features.shape[1]
        self.feature_names_in_ = np.asarray(features.columns, dtype=object)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model_.predict(features)).reshape(-1)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(features)


def split_development_test(
    data: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the fixed random, stratified enrollment-level holdout."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    development, test = train_test_split(
        data,
        test_size=test_size,
        stratify=data[TARGET_COLUMN],
        random_state=RANDOM_STATE,
    )
    return development.copy(), test.copy()


def make_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return model inputs while preserving identifiers outside the model."""
    excluded_columns = [*METADATA_COLUMNS, TARGET_COLUMN]
    return data.drop(columns=excluded_columns)


def make_cv(n_splits: int = DEFAULT_CV_FOLDS) -> StratifiedKFold:
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def build_model_pipeline(
    train_features: pd.DataFrame,
    classifier: Any,
    *,
    scale_numeric: bool,
) -> Pipeline:
    """Combine preprocessing and a scikit-learn classifier."""
    categorical_features = train_features.select_dtypes(exclude="number").columns.tolist()
    numeric_features = train_features.select_dtypes(include="number").columns.tolist()

    numeric_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def build_candidate_models(
    train_features: pd.DataFrame,
    *,
    require_catboost: bool = False,
) -> dict[str, Any]:
    """Build a sanity baseline and five distinct model families."""
    models: dict[str, Any] = {
        "Dummy": DummyClassifier(strategy="prior"),
        "Logistic Regression": build_model_pipeline(
            train_features,
            LogisticRegression(max_iter=2_000, random_state=RANDOM_STATE),
            scale_numeric=True,
        ),
        "Random Forest": build_model_pipeline(
            train_features,
            RandomForestClassifier(
                n_estimators=300,
                n_jobs=1,
                random_state=RANDOM_STATE,
            ),
            scale_numeric=False,
        ),
        "HistGradientBoosting": build_model_pipeline(
            train_features,
            HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            scale_numeric=False,
        ),
        "Neural Network": build_model_pipeline(
            train_features,
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=0.005,
                batch_size=128,
                learning_rate_init=0.001,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.10,
                n_iter_no_change=15,
                random_state=RANDOM_STATE,
            ),
            scale_numeric=True,
        ),
    }

    if CatBoostClassifier is not None:
        models["CatBoost"] = CloneableCatBoostClassifier()
    elif require_catboost:
        raise ImportError(
            "CatBoost is required for this experiment. Install the project "
            "dependencies before running it."
        )
    return models


def compare_models(
    models: dict[str, Any],
    features: pd.DataFrame,
    target: pd.Series,
    cv: StratifiedKFold,
    *,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Compare untuned model families using development cross-validation."""
    rows = []
    for model_name, model in models.items():
        scores = cross_validate(
            model,
            features,
            target,
            cv=cv,
            scoring=SCORING,
            n_jobs=n_jobs,
            error_score="raise",
        )
        rows.append(
            {
                "model": model_name,
                "cv_pr_auc": scores["test_pr_auc"].mean(),
                "cv_roc_auc": scores["test_roc_auc"].mean(),
                "cv_brier": -scores["test_neg_brier"].mean(),
                "cv_pr_auc_std": scores["test_pr_auc"].std(),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("cv_pr_auc", ascending=False)
        .reset_index(drop=True)
    )


def shortlist_models(
    comparison: pd.DataFrame,
    number: int = 2,
) -> list[str]:
    """Select the leading non-dummy families by development PR-AUC."""
    return (
        comparison.loc[comparison["model"].ne("Dummy"), "model"]
        .head(number)
        .tolist()
    )


def build_search(
    model_name: str,
    estimator: Any,
    cv: StratifiedKFold,
    *,
    n_jobs: int = -1,
) -> GridSearchCV | RandomizedSearchCV:
    """Define a compact search space for one shortlisted family."""
    common = {
        "estimator": estimator,
        "scoring": SCORING,
        "refit": "pr_auc",
        "cv": cv,
        "n_jobs": n_jobs,
        "error_score": "raise",
    }

    if model_name == "Logistic Regression":
        return GridSearchCV(
            **common,
            param_grid={
                "classifier__C": [0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 5.0],
            },
        )
    if model_name == "Random Forest":
        return RandomizedSearchCV(
            **common,
            param_distributions={
                "classifier__n_estimators": [300, 500, 700],
                "classifier__max_depth": [None, 12, 20],
                "classifier__min_samples_leaf": [1, 3, 7, 15],
                "classifier__max_features": ["sqrt", 0.5, 0.8],
            },
            n_iter=12,
            random_state=RANDOM_STATE,
        )
    if model_name == "HistGradientBoosting":
        return RandomizedSearchCV(
            **common,
            param_distributions={
                "classifier__learning_rate": [0.03, 0.05, 0.10],
                "classifier__max_iter": [100, 200, 300],
                "classifier__max_leaf_nodes": [15, 31, 63],
                "classifier__min_samples_leaf": [10, 20, 40],
                "classifier__l2_regularization": [0.0, 0.1, 1.0],
            },
            n_iter=12,
            random_state=RANDOM_STATE,
        )
    if model_name == "Neural Network":
        return RandomizedSearchCV(
            **common,
            param_distributions={
                "classifier__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
                "classifier__alpha": [0.0001, 0.001, 0.005, 0.01],
                "classifier__learning_rate_init": [0.0005, 0.001, 0.003],
                "classifier__batch_size": [64, 128, 256],
            },
            n_iter=12,
            random_state=RANDOM_STATE,
        )
    if model_name == "CatBoost":
        return RandomizedSearchCV(
            **common,
            param_distributions={
                "iterations": [300, 500, 700],
                "depth": [4, 6, 8],
                "learning_rate": [0.03, 0.05, 0.10],
                "l2_leaf_reg": [1, 3, 7],
                "random_strength": [0.0, 1.0],
            },
            n_iter=12,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"No tuning space is defined for {model_name}.")


def tune_models(
    model_names: list[str],
    candidates: dict[str, Any],
    features: pd.DataFrame,
    target: pd.Series,
    cv: StratifiedKFold,
    *,
    n_jobs: int = -1,
) -> tuple[dict[str, GridSearchCV | RandomizedSearchCV], pd.DataFrame]:
    """Tune only the model families selected by the baseline comparison."""
    searches = {}
    rows = []
    for model_name in model_names:
        search = build_search(model_name, candidates[model_name], cv, n_jobs=n_jobs)
        search.fit(features, target)
        searches[model_name] = search
        best_index = search.best_index_
        rows.append(
            {
                "model": model_name,
                "best_cv_pr_auc": search.cv_results_["mean_test_pr_auc"][best_index],
                "best_cv_roc_auc": search.cv_results_["mean_test_roc_auc"][best_index],
                "best_cv_brier": -search.cv_results_["mean_test_neg_brier"][best_index],
                "best_parameters": search.best_params_,
            }
        )
    results = (
        pd.DataFrame(rows)
        .sort_values(["best_cv_pr_auc", "best_cv_brier"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return searches, results


def select_calibration(
    estimator: Any,
    features: pd.DataFrame,
    target: pd.Series,
    cv: StratifiedKFold,
    *,
    n_jobs: int = -1,
) -> tuple[Any, np.ndarray, pd.DataFrame, str]:
    """Keep raw or sigmoid-calibrated probabilities by development Brier score."""
    raw_probabilities = cross_val_predict(
        clone(estimator),
        features,
        target,
        cv=cv,
        method="predict_proba",
        n_jobs=n_jobs,
    )[:, 1]
    sigmoid_template = CalibratedClassifierCV(
        estimator=clone(estimator),
        method="sigmoid",
        cv=3,
        n_jobs=1,
    )
    sigmoid_probabilities = cross_val_predict(
        sigmoid_template,
        features,
        target,
        cv=cv,
        method="predict_proba",
        n_jobs=n_jobs,
    )[:, 1]

    versions = {
        "none": raw_probabilities,
        "sigmoid": sigmoid_probabilities,
    }
    rows = []
    for method, probabilities in versions.items():
        rows.append(
            {
                "calibration": method,
                "pr_auc": average_precision_score(target, probabilities),
                "roc_auc": roc_auc_score(target, probabilities),
                "brier": brier_score_loss(target, probabilities),
            }
        )
    comparison = pd.DataFrame(rows).sort_values("brier").reset_index(drop=True)
    selected_method = str(comparison.loc[0, "calibration"])
    selected_template = (
        sigmoid_template if selected_method == "sigmoid" else clone(estimator)
    )
    return (
        selected_template,
        versions[selected_method],
        comparison,
        selected_method,
    )


def evaluate_probabilities(
    target: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Calculate ranking, probability and threshold-dependent metrics."""
    target_array = np.asarray(target)
    prediction = (probabilities >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(target_array, probabilities),
        "PR-AUC": average_precision_score(target_array, probabilities),
        "Brier": brier_score_loss(target_array, probabilities),
        "Accuracy": accuracy_score(target_array, prediction),
        "Precision": precision_score(target_array, prediction, zero_division=0),
        "Recall": recall_score(target_array, prediction, zero_division=0),
        "F1": f1_score(target_array, prediction, zero_division=0),
        "Predicted positive rate": float(prediction.mean()),
        "At-risk prevalence": float(target_array.mean()),
    }


def choose_f1_threshold(
    target: pd.Series | np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    """Choose the threshold maximizing development out-of-fold F1."""
    rows = []
    for threshold in np.linspace(0.10, 0.90, 161):
        prediction = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "precision": precision_score(target, prediction, zero_division=0),
                "recall": recall_score(target, prediction, zero_division=0),
                "f1": f1_score(target, prediction, zero_division=0),
            }
        )
    comparison = pd.DataFrame(rows)
    best_row = comparison.sort_values(
        ["f1", "threshold"],
        ascending=[False, True],
    ).iloc[0]
    return float(best_row["threshold"]), comparison


def run_experiment(table: pd.DataFrame, *, full: bool, jobs: int) -> dict[str, Any]:
    """Select on development data and assess both decision rules on the same holdout."""
    development, test = split_development_test(table)
    features = make_features(development)
    target = development[TARGET_COLUMN]
    cv = make_cv()
    report = {
        "split": {
            "unit": "enrollment",
            "seed": RANDOM_STATE,
            "development": len(development),
            "test": len(test),
            "test_students_seen_in_development": len(
                set(test.id_student).intersection(development.id_student)
            ),
        }
    }
    if full:
        models = build_candidate_models(features, require_catboost=True)
        comparison = compare_models(models, features, target, cv, n_jobs=jobs)
        searches, tuning = tune_models(
            shortlist_models(comparison), models, features, target, cv, n_jobs=jobs,
        )
        winner = tuning.loc[0, "model"]
        chosen = searches[winner]
        template, oof, calibration, method = select_calibration(
            chosen.best_estimator_, features, target, cv, n_jobs=jobs,
        )
        report.update({
            "development_baselines": comparison.to_dict("records"),
            "development_tuning": tuning.to_dict("records"),
            "development_calibration": calibration.to_dict("records"),
        })
        params = chosen.best_params_
    else:
        # Replay the chosen family and settings while re-estimating the threshold.
        winner = "CatBoost"
        method = "none"
        params = dict(iterations=700, depth=4, learning_rate=0.05,
                      l2_leaf_reg=7, random_strength=1.0)
        template = CloneableCatBoostClassifier(**params)
        oof = cross_val_predict(
            template, features, target, cv=cv, method="predict_proba", n_jobs=jobs,
        )[:, 1]
    threshold, _ = choose_f1_threshold(target, oof)
    report["selection"] = {
        "model": winner,
        "parameters": params,
        "calibration": method,
        "threshold": threshold,
    }
    fitted = clone(template).fit(features, target)
    scores = fitted.predict_proba(make_features(test))[:, 1]
    report["test"] = {
        name: evaluate_probabilities(test[TARGET_COLUMN], scores, cutoff)
        for name, cutoff in (("default", 0.50), ("development_f1", threshold))
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_RAW_DATA_DIR,
                        help="Directory containing the extracted OULAD CSV files")
    parser.add_argument("--full", action="store_true",
                        help="Repeat the baseline, tuning and calibration experiments")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel CV workers")
    args = parser.parse_args()
    # Match the original CSV round trip without writing student records to disk.
    features = build_modeling_table(args.data)
    table = pd.read_csv(StringIO(features.to_csv(index=False)))
    result = run_experiment(table, full=args.full, jobs=args.jobs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
