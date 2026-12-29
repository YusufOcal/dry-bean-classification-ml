"""End-to-end reproducible experimental pipeline for Dry Bean morphological classification."""
import json
import time
from pathlib import Path
import pandas as pd

from src.config import RESULTS_DIR, FIGURES_DIR
from src.data_utils import load_and_prepare_data
from src.eda import run_eda
from src.modeling import (
    train_default_models,
    tune_models,
    run_ten_fold_cv_benchmark,
)
from src.feature_selection import (
    compute_training_feature_importances,
    run_feature_selection_ablation,
)
from src.evaluation import (
    evaluate_model_on_test,
    mcnemar_test,
    paired_cv_significance,
)
from src.visualization import (
    plot_class_distribution,
    plot_correlation_heatmap,
    plot_pca_projection,
    plot_default_vs_tuned,
    plot_confusion_matrices,
    plot_per_class_f1,
    plot_feature_importance,
    plot_feature_ablation,
    plot_roc_curves,
)


def main() -> None:
    t_total0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("STEP 1: Loading, Deduplicating, and Splitting UCI Dry Bean Dataset")
    print("=" * 72)
    bundle = load_and_prepare_data()
    class_names = list(bundle.label_encoder.classes_)
    print(json.dumps(bundle.quality_report, indent=2))
    (RESULTS_DIR / "data_quality_report.json").write_text(
        json.dumps(bundle.quality_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("STEP 2: Exploratory Data Analysis (Stats, Correlation, VIF, PCA)")
    print("=" * 72)
    eda_res = run_eda(bundle)
    eda_res["descriptive_stats"].to_csv(RESULTS_DIR / "eda_descriptive_stats.csv", index=False)
    eda_res["corr_matrix"].to_csv(RESULTS_DIR / "eda_correlation_matrix.csv")
    eda_res["vif_df"].to_csv(RESULTS_DIR / "eda_vif.csv", index=False)
    eda_res["class_profile"].to_csv(RESULTS_DIR / "eda_class_profile.csv")
    (RESULTS_DIR / "eda_high_corr_and_pca.json").write_text(
        json.dumps(
            {
                "high_corr_pairs_abs_ge_090": eda_res["high_corr_pairs"],
                "pca_summary": eda_res["pca_summary"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"High-correlation pairs (|r| >= 0.90): {len(eda_res['high_corr_pairs'])}")
    print(f"Top 5 VIF features:\n{eda_res['vif_df'].head(5).to_string(index=False)}")
    print(f"PCA components for >=95% variance: {eda_res['pca_summary']['n_components_95_var']}")

    print("\n" + "=" * 72)
    print("STEP 3: Training Default Baseline Models")
    print("=" * 72)
    default_trained = train_default_models(bundle.X_train, bundle.y_train)

    print("\n" + "=" * 72)
    print("STEP 4: Hyperparameter Optimization via Stratified 5-Fold GridSearchCV")
    print("=" * 72)
    tuned_trained = tune_models(bundle.X_train, bundle.y_train)

    print("\n" + "=" * 72)
    print("STEP 5: Hold-Out Test Set Evaluation (20% Unseen Data)")
    print("=" * 72)
    default_evals = {}
    tuned_evals = {}
    summary_rows = []

    for name in ["SVM", "Random Forest", "KNN", "HistGB"]:
        ev_def = evaluate_model_on_test(
            name=name,
            stage="Default",
            estimator=default_trained[name]["estimator"],
            fit_time_sec=default_trained[name]["fit_time_sec"],
            X_test=bundle.X_test,
            y_test=bundle.y_test,
            class_names=class_names,
        )
        ev_def["summary"]["cv5_accuracy_mean"] = default_trained[name]["cv5_accuracy_mean"]
        ev_def["summary"]["cv5_f1_macro_mean"] = default_trained[name]["cv5_f1_macro_mean"]
        default_evals[name] = ev_def
        summary_rows.append(ev_def["summary"])

        ev_tun = evaluate_model_on_test(
            name=name,
            stage="Tuned",
            estimator=tuned_trained[name]["estimator"],
            fit_time_sec=tuned_trained[name]["fit_time_sec"],
            X_test=bundle.X_test,
            y_test=bundle.y_test,
            class_names=class_names,
        )
        ev_tun["summary"]["cv5_accuracy_mean"] = tuned_trained[name]["cv5_accuracy_mean"]
        ev_tun["summary"]["cv5_f1_macro_mean"] = tuned_trained[name]["cv5_f1_macro_mean"]
        ev_tun["summary"]["n_candidates_searched"] = tuned_trained[name]["n_candidates"]
        ev_tun["summary"]["search_time_sec"] = tuned_trained[name]["search_time_sec"]
        tuned_evals[name] = ev_tun
        summary_rows.append(ev_tun["summary"])

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_DIR / "model_comparison_holdout.csv", index=False)
    print("\nHold-out Test Summary:")
    print(
        summary_df[
            ["model", "stage", "accuracy", "f1_macro", "f1_weighted", "roc_auc_ovr_macro", "fit_time_sec", "pred_time_ms"]
        ].to_string(index=False)
    )

    # Save best hyperparameters & per-class reports & top error pairs
    best_params_all = {
        name: {
            "best_params": tuned_trained[name]["best_params"],
            "n_candidates": tuned_trained[name]["n_candidates"],
            "search_time_sec": tuned_trained[name]["search_time_sec"],
        }
        for name in tuned_trained
    }
    (RESULTS_DIR / "best_hyperparameters.json").write_text(
        json.dumps(best_params_all, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    per_class_rows = []
    for name, ev in tuned_evals.items():
        rep = ev["classification_report"]
        for c in class_names:
            per_class_rows.append(
                {
                    "model": name,
                    "class": c,
                    "precision": rep[c]["precision"],
                    "recall": rep[c]["recall"],
                    "f1_score": rep[c]["f1-score"],
                    "support": int(rep[c]["support"]),
                    "roc_auc": ev["per_class_roc"][c]["auc"],
                }
            )
    pd.DataFrame(per_class_rows).to_csv(RESULTS_DIR / "per_class_metrics_tuned.csv", index=False)

    error_analysis = {
        name: {
            "total_errors": ev["summary"]["total_errors"],
            "top_error_pairs": ev["top_error_pairs"],
            "confusion_matrix": ev["confusion_matrix"].tolist(),
        }
        for name, ev in tuned_evals.items()
    }
    (RESULTS_DIR / "error_analysis_tuned.json").write_text(
        json.dumps(error_analysis, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("STEP 6: Stratified 10-Fold Cross-Validation Benchmark (Literature Protocol)")
    print("=" * 72)
    cv10_results = run_ten_fold_cv_benchmark(tuned_trained, bundle.X_all, bundle.y_all)
    (RESULTS_DIR / "cv10_benchmark.json").write_text(
        json.dumps(cv10_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, res in cv10_results.items():
        print(
            f"  10-Fold CV {name:14s}: Acc={res['accuracy_mean']*100:.2f}% ± {res['accuracy_std']*100:.2f}% | "
            f"Macro-F1={res['f1_macro_mean']*100:.2f}% ± {res['f1_macro_std']*100:.2f}%"
        )

    print("\n" + "=" * 72)
    print("STEP 7: Statistical Significance Testing (McNemar + 10-Fold Paired Tests)")
    print("=" * 72)
    sig_tests = {
        "mcnemar_tuned_svm_vs_tuned_rf": mcnemar_test(
            bundle.y_test, tuned_evals["SVM"]["y_pred"], tuned_evals["Random Forest"]["y_pred"]
        ),
        "mcnemar_tuned_svm_vs_default_svm": mcnemar_test(
            bundle.y_test, tuned_evals["SVM"]["y_pred"], default_evals["SVM"]["y_pred"]
        ),
        "mcnemar_tuned_rf_vs_default_rf": mcnemar_test(
            bundle.y_test, tuned_evals["Random Forest"]["y_pred"], default_evals["Random Forest"]["y_pred"]
        ),
        "mcnemar_tuned_svm_vs_tuned_hgb": mcnemar_test(
            bundle.y_test, tuned_evals["SVM"]["y_pred"], tuned_evals["HistGB"]["y_pred"]
        ),
        "mcnemar_tuned_svm_vs_tuned_knn": mcnemar_test(
            bundle.y_test, tuned_evals["SVM"]["y_pred"], tuned_evals["KNN"]["y_pred"]
        ),
        "cv10_accuracy_svm_vs_rf": paired_cv_significance(
            cv10_results["SVM"]["fold_accuracies"], cv10_results["Random Forest"]["fold_accuracies"]
        ),
        "cv10_f1_macro_svm_vs_rf": paired_cv_significance(
            cv10_results["SVM"]["fold_f1_macros"], cv10_results["Random Forest"]["fold_f1_macros"]
        ),
        "cv10_f1_macro_svm_vs_hgb": paired_cv_significance(
            cv10_results["SVM"]["fold_f1_macros"], cv10_results["HistGB"]["fold_f1_macros"]
        ),
        "cv10_f1_macro_svm_vs_knn": paired_cv_significance(
            cv10_results["SVM"]["fold_f1_macros"], cv10_results["KNN"]["fold_f1_macros"]
        ),
    }
    (RESULTS_DIR / "statistical_significance.json").write_text(
        json.dumps(sig_tests, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(sig_tests, indent=2))

    print("\n" + "=" * 72)
    print("STEP 8: Feature Importance & Feature Selection Ablation (Leakage-Free)")
    print("=" * 72)
    imp_df = compute_training_feature_importances(
        bundle.X_train,
        bundle.y_train,
        tuned_trained["SVM"]["estimator"],
        tuned_trained["Random Forest"]["estimator"],
    )
    imp_df.to_csv(RESULTS_DIR / "feature_importances.csv", index=False)
    print("\nTop 8 Morphological Features (Consensus Ranking):")
    print(
        imp_df[["feature", "svm_perm_norm", "rf_perm_norm", "rf_mdi_norm", "mutual_info_norm", "consensus_score"]]
        .head(8)
        .to_string(index=False)
    )

    ablation_df = run_feature_selection_ablation(
        bundle.X_train,
        bundle.y_train,
        bundle.X_test,
        bundle.y_test,
        tuned_trained["SVM"]["estimator"],
        tuned_trained["Random Forest"]["estimator"],
        imp_df,
        k_values=[4, 6, 8, 10, 12, 14, 16],
    )
    ablation_df.to_csv(RESULTS_DIR / "feature_selection_ablation.csv", index=False)
    print("\nFeature Selection Ablation (SVM & RF Permutation Rankings):")
    print(
        ablation_df[ablation_df["model_label"].isin(["SVM", "Random Forest"])][
            ["model_label", "k_features", "cv5_f1_macro", "test_accuracy", "test_f1_macro", "fit_time_sec", "pred_time_ms"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("STEP 9: Generating 300-DPI Academic Figures")
    print("=" * 72)
    best_model_name = max(tuned_evals.keys(), key=lambda m: tuned_evals[m]["summary"]["f1_macro"])
    generated_figs = [
        plot_class_distribution(bundle.quality_report),
        plot_correlation_heatmap(eda_res["corr_matrix"]),
        plot_pca_projection(eda_res["pca_2d"], bundle.y_all, class_names, eda_res["pca_summary"]),
        plot_default_vs_tuned(summary_df),
        plot_confusion_matrices(tuned_evals["SVM"], tuned_evals["Random Forest"], class_names),
        plot_per_class_f1(tuned_evals, class_names),
        plot_feature_importance(imp_df),
        plot_feature_ablation(ablation_df),
        plot_roc_curves(tuned_evals[best_model_name], best_model_name, class_names),
    ]
    for p in generated_figs:
        print(f"  Saved figure: {p}")

    elapsed = time.perf_counter() - t_total0
    print("\n" + "=" * 72)
    print(f"ALL EXPERIMENTS COMPLETED SUCCESSFULLY in {elapsed:.1f}s!")
    print(f"Best model on unseen test set (by Macro-F1): {best_model_name}")
    print("=" * 72)


if __name__ == "__main__":
    main()
