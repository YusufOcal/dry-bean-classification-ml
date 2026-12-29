"""Feature importance analysis and leakage-free feature selection ablation experiments."""
import time
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import FEATURE_COLS, RANDOM_STATE, CV_FOLDS_TUNING


def compute_training_feature_importances(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    tuned_svm: Any,
    tuned_rf: Any,
) -> pd.DataFrame:
    """Compute RF MDI, Mutual Information, and 5-fold CV Permutation Importance strictly on X_train."""
    print("[Feature Importance] Computing RF MDI, Mutual Information, and CV Permutation Importances...")
    # 1. RF MDI importance (from tuned RF fitted on X_train)
    rf_mdi = tuned_rf.named_steps["clf"].feature_importances_

    # 2. Mutual Information on X_train
    mi = mutual_info_classif(X_train.values, y_train, random_state=RANDOM_STATE)

    # 3. Leakage-free 5-fold CV Permutation Importance on X_train (SVM and RF)
    cv = StratifiedKFold(n_splits=CV_FOLDS_TUNING, shuffle=True, random_state=RANDOM_STATE)
    svm_perm_folds = []
    rf_perm_folds = []

    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_va = y_train[train_idx], y_train[val_idx]

        svm_fold = clone(tuned_svm)
        svm_fold.set_params(clf__probability=False)
        svm_fold.fit(X_tr, y_tr)
        perm_svm = permutation_importance(
            svm_fold,
            X_va,
            y_va,
            scoring="f1_macro",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        svm_perm_folds.append(perm_svm.importances_mean)

        rf_fold = clone(tuned_rf)
        rf_fold.fit(X_tr, y_tr)
        perm_rf = permutation_importance(
            rf_fold,
            X_va,
            y_va,
            scoring="f1_macro",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf_perm_folds.append(perm_rf.importances_mean)

    svm_perm_mean = np.mean(svm_perm_folds, axis=0)
    svm_perm_std = np.std(svm_perm_folds, axis=0)
    rf_perm_mean = np.mean(rf_perm_folds, axis=0)
    rf_perm_std = np.std(rf_perm_folds, axis=0)

    def _norm(arr: np.ndarray) -> np.ndarray:
        arr_clip = np.clip(arr, 0.0, None)
        s = arr_clip.sum()
        return arr_clip / s if s > 0 else arr_clip

    imp_df = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "rf_mdi": rf_mdi,
            "rf_mdi_norm": _norm(rf_mdi),
            "mutual_info": mi,
            "mutual_info_norm": _norm(mi),
            "svm_perm_mean": svm_perm_mean,
            "svm_perm_std": svm_perm_std,
            "svm_perm_norm": _norm(svm_perm_mean),
            "rf_perm_mean": rf_perm_mean,
            "rf_perm_std": rf_perm_std,
            "rf_perm_norm": _norm(rf_perm_mean),
        }
    )
    imp_df["consensus_score"] = (
        imp_df["rf_mdi_norm"]
        + imp_df["mutual_info_norm"]
        + imp_df["svm_perm_norm"]
        + imp_df["rf_perm_norm"]
    ) / 4.0

    imp_df = imp_df.sort_values("consensus_score", ascending=False).reset_index(drop=True)
    return imp_df


def run_feature_selection_ablation(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    tuned_svm: Any,
    tuned_rf: Any,
    imp_df: pd.DataFrame,
    k_values: List[int] = None,
) -> pd.DataFrame:
    """Evaluate Tuned SVM and Tuned RF across top-k morphological feature subsets."""
    if k_values is None:
        k_values = [4, 6, 8, 10, 12, 14, 16]

    print("[Ablation] Running feature selection ablation for SVM and Random Forest...")
    cv = StratifiedKFold(n_splits=CV_FOLDS_TUNING, shuffle=True, random_state=RANDOM_STATE)

    svm_ranked = imp_df.sort_values("svm_perm_mean", ascending=False)["feature"].tolist()
    rf_ranked = imp_df.sort_values("rf_perm_mean", ascending=False)["feature"].tolist()
    consensus_ranked = imp_df.sort_values("consensus_score", ascending=False)["feature"].tolist()

    model_specs = [
        ("SVM", tuned_svm, svm_ranked, "SVM Permutation"),
        ("Random Forest", tuned_rf, rf_ranked, "RF Permutation"),
        ("SVM (Consensus)", tuned_svm, consensus_ranked, "Consensus"),
        ("Random Forest (Consensus)", tuned_rf, consensus_ranked, "Consensus"),
    ]

    rows = []
    for label, base_est, ranked_feats, strategy in model_specs:
        for k in k_values:
            selected = ranked_feats[:k]
            X_tr_sub = X_train[selected]
            X_te_sub = X_test[selected]

            est_cv = clone(base_est)
            if "SVM" in label:
                est_cv.set_params(clf__probability=False)

            cv_out = cross_validate(
                est_cv,
                X_tr_sub,
                y_train,
                cv=cv,
                scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
                n_jobs=-1,
            )

            est_fit = clone(base_est)
            if "SVM" in label:
                est_fit.set_params(clf__probability=False)

            t0 = time.perf_counter()
            est_fit.fit(X_tr_sub, y_train)
            fit_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = est_fit.predict(X_te_sub)
            pred_time = time.perf_counter() - t1

            rows.append(
                {
                    "model_label": label,
                    "ranking_strategy": strategy,
                    "k_features": k,
                    "selected_features": ", ".join(selected),
                    "cv5_accuracy": float(np.mean(cv_out["test_accuracy"])),
                    "cv5_f1_macro": float(np.mean(cv_out["test_f1_macro"])),
                    "test_accuracy": float(accuracy_score(y_test, y_pred)),
                    "test_f1_macro": float(f1_score(y_test, y_pred, average="macro")),
                    "test_precision_macro": float(
                        precision_score(y_test, y_pred, average="macro")
                    ),
                    "test_recall_macro": float(
                        recall_score(y_test, y_pred, average="macro")
                    ),
                    "fit_time_sec": round(fit_time, 4),
                    "pred_time_ms": round(pred_time * 1000.0, 3),
                }
            )

    return pd.DataFrame(rows)
