"""Evaluation metrics, per-class analysis, confusion analysis, and statistical significance tests."""
import time
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_rel, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize


def evaluate_model_on_test(
    name: str,
    stage: str,
    estimator: Any,
    fit_time_sec: float,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Compute comprehensive test-set metrics, per-class scores, confusion matrix, and ROC curves."""
    t0 = time.perf_counter()
    y_pred = estimator.predict(X_test)
    pred_time = time.perf_counter() - t0

    y_proba = estimator.predict_proba(X_test)
    n_classes = len(class_names)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

    roc_auc_macro = float(
        roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="macro")
    )
    roc_auc_weighted = float(
        roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="weighted")
    )

    per_class_roc = {}
    for i, cname in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
        per_class_roc[cname] = {
            "fpr": fpr,
            "tpr": tpr,
            "auc": float(auc(fpr, tpr)),
        }

    cm = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    # Extract top misclassified pairs
    error_pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                error_pairs.append(
                    {
                        "true_class": class_names[i],
                        "predicted_class": class_names[j],
                        "count": int(cm[i, j]),
                        "pct_of_true_class": round(100.0 * cm_norm[i, j], 2),
                    }
                )
    error_pairs.sort(key=lambda x: x["count"], reverse=True)

    summary = {
        "model": name,
        "stage": stage,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
        "roc_auc_ovr_macro": roc_auc_macro,
        "roc_auc_ovr_weighted": roc_auc_weighted,
        "fit_time_sec": round(fit_time_sec, 4),
        "pred_time_ms": round(pred_time * 1000.0, 3),
        "total_errors": int((y_pred != y_test).sum()),
        "test_samples": int(len(y_test)),
    }

    return {
        "summary": summary,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "confusion_matrix": cm,
        "confusion_matrix_norm": cm_norm,
        "classification_report": report_dict,
        "top_error_pairs": error_pairs[:10],
        "per_class_roc": per_class_roc,
    }


def mcnemar_test(
    y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray
) -> Dict[str, Any]:
    """Run exact two-sided McNemar's test comparing two classifiers on the same test set."""
    correct_a = y_pred_a == y_true
    correct_b = y_pred_b == y_true
    n01 = int(np.sum((~correct_a) & correct_b))  # A wrong, B right
    n10 = int(np.sum(correct_a & (~correct_b)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n01, n10), n_disc, 0.5, alternative="two-sided").pvalue)

    return {
        "a_only_correct_n10": n10,
        "b_only_correct_n01": n01,
        "discordant_total": n_disc,
        "p_value_exact": p_val,
        "significant_at_0_05": bool(p_val < 0.05),
    }


def paired_cv_significance(
    scores_a: List[float], scores_b: List[float]
) -> Dict[str, Any]:
    """Compute paired t-test and Wilcoxon signed-rank test on fold-level CV scores."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    diff = a - b
    t_stat, t_p = ttest_rel(a, b)
    if np.allclose(diff, 0):
        w_stat, w_p = 0.0, 1.0
    else:
        w_stat, w_p = wilcoxon(a, b)
    return {
        "mean_diff_a_minus_b": float(np.mean(diff)),
        "paired_t_stat": float(t_stat),
        "paired_t_pvalue": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_pvalue": float(w_p),
        "significant_t_0_05": bool(t_p < 0.05),
        "significant_w_0_05": bool(w_p < 0.05),
    }
