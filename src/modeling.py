"""Leakage-free model training, GridSearchCV hyperparameter tuning, and 10-fold CV benchmark."""
import time
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from src.config import RANDOM_STATE, CV_FOLDS_TUNING, CV_FOLDS_BENCHMARK


def build_default_models() -> Dict[str, Pipeline]:
    """Return baseline models with default hyperparameters inside leakage-free pipelines."""
    return {
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(probability=True, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
            ]
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_jobs=1)),
            ]
        ),
        "HistGB": Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(random_state=RANDOM_STATE),
                ),
            ]
        ),
    }


def _yeo_johnson_pipe() -> Pipeline:
    """Standardize before Yeo-Johnson to prevent numeric overflow on large Area values."""
    return Pipeline(
        [
            ("std", StandardScaler()),
            ("yj", PowerTransformer(method="yeo-johnson", standardize=True)),
        ]
    )


def build_search_spaces() -> Dict[str, Tuple[Pipeline, Any]]:
    """Return pipelines and systematic hyperparameter grids for GridSearchCV."""
    svm_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(probability=False, random_state=RANDOM_STATE)),
        ]
    )
    svm_grid = [
        {
            "scaler": [StandardScaler(), _yeo_johnson_pipe()],
            "clf__kernel": ["rbf"],
            "clf__C": [1.0, 5.0, 10.0, 50.0, 100.0],
            "clf__gamma": ["scale", 0.01, 0.05, 0.1],
            "clf__class_weight": [None, "balanced"],
        },
        {
            "scaler": [StandardScaler(), _yeo_johnson_pipe()],
            "clf__kernel": ["linear"],
            "clf__C": [0.1, 1.0, 10.0],
            "clf__class_weight": [None, "balanced"],
        },
    ]

    rf_pipe = Pipeline(
        [
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
        ]
    )
    rf_grid = {
        "clf__n_estimators": [150, 300],
        "clf__max_depth": [None, 15, 25],
        "clf__min_samples_split": [2, 5],
        "clf__min_samples_leaf": [1, 2],
        "clf__max_features": ["sqrt", "log2"],
        "clf__class_weight": [None, "balanced_subsample"],
    }

    knn_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_jobs=1)),
        ]
    )
    knn_grid = {
        "scaler": [StandardScaler(), _yeo_johnson_pipe()],
        "clf__n_neighbors": [5, 9, 13, 17, 21, 27],
        "clf__weights": ["uniform", "distance"],
        "clf__metric": ["euclidean", "manhattan"],
    }

    hgb_pipe = Pipeline(
        [
            (
                "clf",
                HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            ),
        ]
    )
    hgb_grid = {
        "clf__max_iter": [150, 300],
        "clf__max_depth": [None, 6, 10],
        "clf__learning_rate": [0.05, 0.1],
        "clf__l2_regularization": [0.0, 1.0],
        "clf__min_samples_leaf": [15, 30],
    }

    return {
        "SVM": (svm_pipe, svm_grid),
        "Random Forest": (rf_pipe, rf_grid),
        "KNN": (knn_pipe, knn_grid),
        "HistGB": (hgb_pipe, hgb_grid),
    }


def _serialize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in params.items():
        if isinstance(v, StandardScaler):
            out[k] = "StandardScaler"
        elif isinstance(v, PowerTransformer):
            out[k] = "PowerTransformer(Yeo-Johnson)"
        elif isinstance(v, Pipeline):
            out[k] = "StandardScaler+PowerTransformer(Yeo-Johnson)"
        else:
            out[k] = v
    return out


def train_default_models(
    X_train: pd.DataFrame, y_train: np.ndarray
) -> Dict[str, Dict[str, Any]]:
    """Fit all default baseline models and measure fit time and 5-fold CV scores."""
    cv = StratifiedKFold(n_splits=CV_FOLDS_TUNING, shuffle=True, random_state=RANDOM_STATE)
    default_models = build_default_models()
    results = {}

    for name, pipe in default_models.items():
        print(f"[Default] Training {name}...")
        cv_out = cross_validate(
            clone(pipe),
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=-1,
        )
        t0 = time.perf_counter()
        fitted = clone(pipe).fit(X_train, y_train)
        fit_time = time.perf_counter() - t0

        results[name] = {
            "estimator": fitted,
            "fit_time_sec": round(fit_time, 4),
            "cv5_accuracy_mean": float(np.mean(cv_out["test_accuracy"])),
            "cv5_accuracy_std": float(np.std(cv_out["test_accuracy"])),
            "cv5_f1_macro_mean": float(np.mean(cv_out["test_f1_macro"])),
            "cv5_f1_macro_std": float(np.std(cv_out["test_f1_macro"])),
        }
    return results


def tune_models(
    X_train: pd.DataFrame, y_train: np.ndarray
) -> Dict[str, Dict[str, Any]]:
    """Run Stratified 5-Fold GridSearchCV (optimizing macro-F1) for all models."""
    cv = StratifiedKFold(n_splits=CV_FOLDS_TUNING, shuffle=True, random_state=RANDOM_STATE)
    search_spaces = build_search_spaces()
    results = {}

    for name, (pipe, grid) in search_spaces.items():
        print(f"[Tuning] Running GridSearchCV for {name}...")
        t_search0 = time.perf_counter()
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
            verbose=0,
        )
        gs.fit(X_train, y_train)
        search_time = time.perf_counter() - t_search0

        # Measure clean refit time of best estimator on X_train
        best_est = clone(gs.best_estimator_)
        if name == "SVM":
            best_est.set_params(clf__probability=True)
        t_fit0 = time.perf_counter()
        best_est.fit(X_train, y_train)
        fit_time = time.perf_counter() - t_fit0

        # Compute 5-fold accuracy + macro-F1 on X_train for best estimator
        cv_est = clone(gs.best_estimator_)
        cv_out = cross_validate(
            cv_est,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=-1,
        )

        best_params_clean = _serialize_params(gs.best_params_)
        print(
            f"  -> Best {name}: CV5 Macro-F1={gs.best_score_:.4f} | "
            f"Params={best_params_clean} ({search_time:.1f}s)"
        )

        results[name] = {
            "estimator": best_est,
            "best_params": best_params_clean,
            "search_time_sec": round(search_time, 2),
            "n_candidates": int(len(gs.cv_results_["params"])),
            "fit_time_sec": round(fit_time, 4),
            "cv5_accuracy_mean": float(np.mean(cv_out["test_accuracy"])),
            "cv5_accuracy_std": float(np.std(cv_out["test_accuracy"])),
            "cv5_f1_macro_mean": float(np.mean(cv_out["test_f1_macro"])),
            "cv5_f1_macro_std": float(np.std(cv_out["test_f1_macro"])),
            "cv_results_df": pd.DataFrame(gs.cv_results_),
        }
    return results


def run_ten_fold_cv_benchmark(
    tuned_models: Dict[str, Dict[str, Any]],
    X_all: pd.DataFrame,
    y_all: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate tuned pipelines with Stratified 10-Fold CV for direct literature comparison."""
    cv10 = StratifiedKFold(
        n_splits=CV_FOLDS_BENCHMARK, shuffle=True, random_state=RANDOM_STATE
    )
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
    }
    cv10_results = {}
    for name, info in tuned_models.items():
        print(f"[10-Fold CV] Evaluating tuned {name}...")
        est = clone(info["estimator"])
        # Turn off SVC probability calibration inside CV benchmark for clean speed
        if name == "SVM":
            est.set_params(clf__probability=False)
        out = cross_validate(est, X_all, y_all, cv=cv10, scoring=scoring, n_jobs=-1)
        cv10_results[name] = {
            "accuracy_mean": float(np.mean(out["test_accuracy"])),
            "accuracy_std": float(np.std(out["test_accuracy"])),
            "f1_macro_mean": float(np.mean(out["test_f1_macro"])),
            "f1_macro_std": float(np.std(out["test_f1_macro"])),
            "f1_weighted_mean": float(np.mean(out["test_f1_weighted"])),
            "precision_macro_mean": float(np.mean(out["test_precision_macro"])),
            "recall_macro_mean": float(np.mean(out["test_recall_macro"])),
            "fold_accuracies": [float(v) for v in out["test_accuracy"]],
            "fold_f1_macros": [float(v) for v in out["test_f1_macro"]],
        }
    return cv10_results
