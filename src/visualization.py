"""Publication-quality 300-DPI visualizations for Dry Bean classification experiments."""
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURES_DIR, CLASS_DISPLAY

# Global publication styling
plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    }
)

PALETTE_7 = [
    "#1f77b4",  # Barbunya
    "#d62728",  # Bombay
    "#2ca02c",  # Cali
    "#ff7f0e",  # Dermason
    "#9467bd",  # Horoz
    "#17becf",  # Seker
    "#8c564b",  # Sira
]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_class_distribution(quality_report: Dict[str, Any]) -> Path:
    """Fig 1: Clean dataset class distribution bar chart."""
    _ensure_dir(FIGURES_DIR)
    counts = quality_report["clean_class_counts"]
    items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    labels = [CLASS_DISPLAY.get(k, k) for k, _ in items]
    values = [v for _, v in items]
    total = sum(values)

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    colors = sns.color_palette("viridis", len(labels))
    bars = ax.bar(labels, values, color=colors, edgecolor="#222222", linewidth=0.7, width=0.65)

    for bar, val in zip(bars, values):
        pct = 100.0 * val / total
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 55,
            f"{val:,}\n(%{pct:.1f})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax.set_title("Temizlenmiş Veri Setinde Kuru Fasulye Türlerinin Sınıf Dağılımı")
    ax.set_xlabel("Kuru Fasulye Türü")
    ax.set_ylabel("Örnek Sayısı")
    ax.set_ylim(0, max(values) * 1.18)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ratio = quality_report["imbalance_ratio_max_to_min"]
    dups = quality_report["exact_duplicates_removed"]
    ax.annotate(
        f"Toplam: {total:,} örnek ({dups} tekrarlı kayıt temizlendi)\nDengesizlik oranı (Maks/Min): {ratio:.2f}:1",
        xy=(0.98, 0.94),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f4f6f9", edgecolor="#888888"),
    )

    out = FIGURES_DIR / "fig1_class_distribution.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> Path:
    """Fig 2: 16x16 Pearson correlation heatmap."""
    _ensure_dir(FIGURES_DIR)
    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.78, "label": "Pearson Korelasyon Katsayısı (r)"},
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("16 Morfolojik Özellik Arasındaki Pearson Korelasyon Matrisi", pad=14)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    out = FIGURES_DIR / "fig2_correlation_heatmap.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pca_projection(
    pca_2d: np.ndarray,
    y_all: np.ndarray,
    class_names: List[str],
    pca_summary: Dict[str, Any],
) -> Path:
    """Fig 3: 2D PCA projection highlighting class separability and overlap."""
    _ensure_dir(FIGURES_DIR)
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    ev1 = pca_summary["explained_variance_ratio"][0] * 100
    ev2 = pca_summary["explained_variance_ratio"][1] * 100

    for idx, cname in enumerate(class_names):
        mask = y_all == idx
        ax.scatter(
            pca_2d[mask, 0],
            pca_2d[mask, 1],
            s=12,
            alpha=0.52,
            color=PALETTE_7[idx],
            label=CLASS_DISPLAY.get(cname, cname),
            edgecolors="none",
        )

    ax.set_title("Morfolojik Özelliklerin 2B Temel Bileşen Analizi (PCA) İzdüşümü")
    ax.set_xlabel(f"1. Temel Bileşen (PC1 — Açıklanan Varyans: %{ev1:.1f})")
    ax.set_ylabel(f"2. Temel Bileşen (PC2 — Açıklanan Varyans: %{ev2:.1f})")
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="Fasulye Türü", markerscale=2.2, frameon=True, loc="upper right")

    out = FIGURES_DIR / "fig3_pca_projection.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_default_vs_tuned(summary_df: pd.DataFrame) -> Path:
    """Fig 4: Grouped bar comparison of Default vs Tuned Accuracy and Macro-F1."""
    _ensure_dir(FIGURES_DIR)
    models = ["SVM", "Random Forest", "KNN", "HistGB"]
    default_df = summary_df[summary_df["stage"] == "Default"].set_index("model").loc[models]
    tuned_df = summary_df[summary_df["stage"] == "Tuned"].set_index("model").loc[models]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    x = np.arange(len(models))
    width = 0.35

    metrics = [
        ("accuracy", "Doğruluk (Accuracy)"),
        ("f1_macro", "Macro F1-Skoru"),
    ]

    for ax, (col, title) in zip(axes, metrics):
        b1 = ax.bar(
            x - 0.19,
            default_df[col] * 100,
            width=0.35,
            label="Varsayılan (Default)",
            color="#7f9bb8",
            edgecolor="#222222",
            linewidth=0.7,
        )
        b2 = ax.bar(
            x + 0.19,
            tuned_df[col] * 100,
            width=0.35,
            label="Optimize (GridSearchCV)",
            color="#1b4f72",
            edgecolor="#222222",
            linewidth=0.7,
        )

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.10,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(90.5, 94.8)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=True)

    axes[0].set_ylabel("Test Seti Performansı (%)")
    fig.suptitle(
        "Hiperparametre Optimizasyonunun Test Performansına Etkisi (%20 Ayrılmış Test Seti)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )

    out = FIGURES_DIR / "fig4_default_vs_tuned_models.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrices(
    svm_eval: Dict[str, Any],
    rf_eval: Dict[str, Any],
    class_names: List[str],
) -> Path:
    """Fig 5: Side-by-side normalized + count confusion matrices for Tuned SVM and Tuned RF."""
    _ensure_dir(FIGURES_DIR)
    disp_labels = [CLASS_DISPLAY.get(c, c) for c in class_names]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6))

    for ax, (title, ev) in zip(
        axes,
        [
            (
                f"Optimize SVM\n(Doğruluk: %{svm_eval['summary']['accuracy']*100:.2f} | "
                f"Macro-F1: %{svm_eval['summary']['f1_macro']*100:.2f})",
                svm_eval,
            ),
            (
                f"Optimize Random Forest\n(Doğruluk: %{rf_eval['summary']['accuracy']*100:.2f} | "
                f"Macro-F1: %{rf_eval['summary']['f1_macro']*100:.2f})",
                rf_eval,
            ),
        ],
    ):
        cm = ev["confusion_matrix"]
        cm_norm = ev["confusion_matrix_norm"] * 100.0
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] > 0:
                    annot[i, j] = f"{cm_norm[i, j]:.1f}%\n({cm[i, j]})"
                else:
                    annot[i, j] = "0"

        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            xticklabels=disp_labels,
            yticklabels=disp_labels,
            linewidths=0.5,
            cbar_kws={"shrink": 0.82, "label": "Satır Yüzdesi (%)"},
            annot_kws={"size": 8.0},
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")
        ax.tick_params(axis="x", rotation=30)
        ax.tick_params(axis="y", rotation=0)

    out = FIGURES_DIR / "fig5_confusion_matrices.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_class_f1(
    tuned_evals: Dict[str, Dict[str, Any]], class_names: List[str]
) -> Path:
    """Fig 6: Per-class F1-score comparison across all 4 tuned models."""
    _ensure_dir(FIGURES_DIR)
    models = ["SVM", "Random Forest", "KNN", "HistGB"]
    disp_labels = [CLASS_DISPLAY.get(c, c) for c in class_names]
    colors = ["#1b4f72", "#2e86c1", "#e67e22", "#27ae60"]

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    x = np.arange(len(class_names))
    width = 0.20

    for idx, (m, color) in enumerate(zip(models, colors)):
        rep = tuned_evals[m]["classification_report"]
        f1s = [rep[c]["f1-score"] * 100.0 for c in class_names]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            f1s,
            width,
            label=m,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
        )
        if m == "SVM":
            for bar, val in zip(bars, f1s):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.35,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#1b4f72",
                )

    ax.set_title(
        "Optimize Edilmiş Modellerin Fasulye Türlerine Göre F1-Skoru Karşılaştırması",
        pad=32,
    )
    ax.set_xlabel("Kuru Fasulye Türü")
    ax.set_ylabel("F1-Skoru (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(disp_labels)
    ax.set_ylim(82.0, 102.5)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        frameon=True,
    )

    out = FIGURES_DIR / "fig6_per_class_f1.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_feature_importance(imp_df: pd.DataFrame) -> Path:
    """Fig 7: Multi-method normalized feature importance comparison."""
    _ensure_dir(FIGURES_DIR)
    df_plot = imp_df.sort_values("consensus_score", ascending=True)
    y = np.arange(len(df_plot))
    h = 0.20

    fig, ax = plt.subplots(figsize=(9.8, 7.2))
    ax.barh(y + 1.5 * h, df_plot["svm_perm_norm"] * 100, h, label="SVM Permütasyon (5-Kat CV)", color="#1b4f72")
    ax.barh(y + 0.5 * h, df_plot["rf_perm_norm"] * 100, h, label="RF Permütasyon (5-Kat CV)", color="#2e86c1")
    ax.barh(y - 0.5 * h, df_plot["rf_mdi_norm"] * 100, h, label="RF Gini (MDI)", color="#27ae60")
    ax.barh(y - 1.5 * h, df_plot["mutual_info_norm"] * 100, h, label="Karşılıklı Bilgi (MI)", color="#e67e22")

    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["feature"])
    ax.set_xlabel("Normalize Edilmiş Özellik Önemi (%)")
    ax.set_title("Morfolojik Özelliklerin Çoklu Yöntemle Önem Sıralaması (Yalnızca Eğitim Seti)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)

    out = FIGURES_DIR / "fig7_feature_importance.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_feature_ablation(ablation_df: pd.DataFrame) -> Path:
    """Fig 8: Feature subset ablation (k=4..16) showing Macro-F1 and inference time trade-off."""
    _ensure_dir(FIGURES_DIR)
    svm_df = ablation_df[ablation_df["model_label"] == "SVM"].sort_values("k_features")
    rf_df = ablation_df[ablation_df["model_label"] == "Random Forest"].sort_values("k_features")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Left: Macro-F1 vs k
    ax = axes[0]
    ax.plot(
        svm_df["k_features"],
        svm_df["test_f1_macro"] * 100,
        marker="o",
        linewidth=2.2,
        color="#1b4f72",
        label="Optimize SVM (Test Macro-F1)",
    )
    ax.plot(
        svm_df["k_features"],
        svm_df["cv5_f1_macro"] * 100,
        marker="o",
        linestyle="--",
        linewidth=1.5,
        alpha=0.75,
        color="#5dade2",
        label="Optimize SVM (5-Kat CV Macro-F1)",
    )
    ax.plot(
        rf_df["k_features"],
        rf_df["test_f1_macro"] * 100,
        marker="s",
        linewidth=2.2,
        color="#27ae60",
        label="Optimize RF (Test Macro-F1)",
    )
    ax.plot(
        rf_df["k_features"],
        rf_df["cv5_f1_macro"] * 100,
        marker="s",
        linestyle="--",
        linewidth=1.5,
        alpha=0.75,
        color="#82e0aa",
        label="Optimize RF (5-Kat CV Macro-F1)",
    )

    for _, row in svm_df.iterrows():
        y_off = 0.0 if int(row["k_features"]) == 4 else 0.16
        x_off = 0.85 if int(row["k_features"]) == 4 else 0.0
        ax.annotate(
            f"{row['test_f1_macro']*100:.2f}",
            (row["k_features"] + x_off, row["test_f1_macro"] * 100 + y_off),
            ha="center",
            va="center" if int(row["k_features"]) == 4 else "bottom",
            fontsize=8.0,
            color="#1b4f72",
            fontweight="bold",
        )

    ax.set_title("Özellik Sayısına Göre Sınıflandırma Performansı")
    ax.set_xlabel("Seçilen Morfolojik Özellik Sayısı (k)")
    ax.set_ylabel("Macro F1-Skoru (%)")
    ax.set_xticks(svm_df["k_features"].tolist())
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Right: Fit time vs k
    ax2 = axes[1]
    ax2.plot(
        svm_df["k_features"],
        svm_df["fit_time_sec"],
        marker="o",
        linewidth=2.2,
        color="#1b4f72",
        label="Optimize SVM (Eğitim Süresi)",
    )
    ax2.plot(
        rf_df["k_features"],
        rf_df["fit_time_sec"],
        marker="s",
        linewidth=2.2,
        color="#27ae60",
        label="Optimize RF (Eğitim Süresi)",
    )
    ax2.set_title("Özellik Sayısına Göre Eğitim Süresi")
    ax2.set_xlabel("Seçilen Morfolojik Özellik Sayısı (k)")
    ax2.set_ylabel("Eğitim Süresi (saniye)")
    ax2.set_xticks(svm_df["k_features"].tolist())
    ax2.grid(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Özellik Seçimi Ablasyon Analizi (Permütasyon Önemi Sıralamasıyla)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )

    out = FIGURES_DIR / "fig8_feature_selection_ablation.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_roc_curves(
    best_eval: Dict[str, Any], model_name: str, class_names: List[str]
) -> Path:
    """Fig 9: One-vs-Rest ROC curves for the best model."""
    _ensure_dir(FIGURES_DIR)
    fig, ax = plt.subplots(figsize=(7.6, 5.8))

    for idx, cname in enumerate(class_names):
        roc_info = best_eval["per_class_roc"][cname]
        ax.plot(
            roc_info["fpr"],
            roc_info["tpr"],
            color=PALETTE_7[idx],
            linewidth=2.0,
            label=f"{CLASS_DISPLAY.get(cname, cname)} (AUC = {roc_info['auc']:.4f})",
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Rastgele Sınıflandırıcı")
    ax.set_xlim(-0.01, 0.35)
    ax.set_ylim(0.75, 1.01)
    ax.set_xlabel("Yanlış Pozitif Oranı (False Positive Rate — Yakınlaştırılmış)")
    ax.set_ylabel("Doğru Pozitif Oranı (True Positive Rate)")
    ax.set_title(
        f"Optimize {model_name} — Sınıf Bazlı One-vs-Rest ROC Eğrileri "
        f"(Macro AUC = {best_eval['summary']['roc_auc_ovr_macro']:.4f})"
    )
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)

    out = FIGURES_DIR / "fig9_roc_curves_ovr.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
