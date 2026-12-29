"""Exploratory Data Analysis: summary stats, skewness, correlation, VIF, and PCA."""
from typing import Dict, Any
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import FEATURE_COLS, TARGET_COL
from src.data_utils import DatasetBundle


def run_eda(bundle: DatasetBundle) -> Dict[str, Any]:
    """Compute descriptive statistics, skewness, outlier rates, correlation, VIF, and PCA."""
    df = bundle.clean_df
    X = df[FEATURE_COLS]

    # 1. Descriptive statistics + skewness/kurtosis + IQR outlier counts
    stats_rows = []
    for col in FEATURE_COLS:
        s = X[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        n_iqr_outliers = int(((s < (q1 - 1.5 * iqr)) | (s > (q3 + 1.5 * iqr))).sum())
        stats_rows.append(
            {
                "feature": col,
                "mean": float(s.mean()),
                "std": float(s.std()),
                "min": float(s.min()),
                "q25": float(q1),
                "median": float(s.median()),
                "q75": float(q3),
                "max": float(s.max()),
                "skewness": float(skew(s)),
                "kurtosis": float(kurtosis(s)),
                "iqr_outliers": n_iqr_outliers,
                "iqr_outlier_pct": round(100.0 * n_iqr_outliers / len(s), 2),
            }
        )
    desc_df = pd.DataFrame(stats_rows)

    # 2. Correlation matrix & high-correlation pairs (|r| >= 0.90)
    corr_matrix = X.corr(method="pearson")
    high_corr_pairs = []
    for i in range(len(FEATURE_COLS)):
        for j in range(i + 1, len(FEATURE_COLS)):
            r = float(corr_matrix.iloc[i, j])
            if abs(r) >= 0.90:
                high_corr_pairs.append(
                    {
                        "feature_1": FEATURE_COLS[i],
                        "feature_2": FEATURE_COLS[j],
                        "pearson_r": round(r, 4),
                    }
                )
    high_corr_pairs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    # 3. Variance Inflation Factor (VIF) on standardized features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)
    vif_rows = []
    for idx, col in enumerate(FEATURE_COLS):
        vif_val = float(variance_inflation_factor(X_scaled, idx))
        vif_rows.append({"feature": col, "vif": round(vif_val, 2)})
    vif_df = pd.DataFrame(vif_rows).sort_values("vif", ascending=False).reset_index(drop=True)

    # 4. Per-class mean morphological profile
    class_profile = df.groupby(TARGET_COL)[FEATURE_COLS].mean()

    # 5. PCA variance explained & 2D projection for visualization
    pca_full = PCA(random_state=42)
    X_pca_full = pca_full.fit_transform(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    pca_summary = {
        "explained_variance_ratio": [round(float(v), 4) for v in pca_full.explained_variance_ratio_],
        "cumulative_variance_ratio": [round(float(v), 4) for v in cum_var],
        "n_components_95_var": int(np.argmax(cum_var >= 0.95) + 1),
        "n_components_99_var": int(np.argmax(cum_var >= 0.99) + 1),
    }

    return {
        "descriptive_stats": desc_df,
        "corr_matrix": corr_matrix,
        "high_corr_pairs": high_corr_pairs,
        "vif_df": vif_df,
        "class_profile": class_profile,
        "pca_2d": X_pca_full[:, :2],
        "pca_summary": pca_summary,
    }
