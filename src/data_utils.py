"""Data loading, quality inspection, exact deduplication, and stratified splitting."""
from dataclasses import dataclass
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import DATASET_XLSX, FEATURE_COLS, TARGET_COL, RANDOM_STATE, TEST_SIZE


@dataclass
class DatasetBundle:
    raw_df: pd.DataFrame
    clean_df: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    X_all: pd.DataFrame
    y_all: np.ndarray
    label_encoder: LabelEncoder
    quality_report: Dict[str, Any]


def load_and_prepare_data() -> DatasetBundle:
    """Load the official UCI Dry Bean Dataset, inspect quality, deduplicate, and split.

    Exact duplicate rows are removed BEFORE train/test splitting to prevent
    data leakage between training and evaluation sets.
    """
    raw_df = pd.read_excel(DATASET_XLSX)

    missing_total = int(raw_df.isnull().sum().sum())
    exact_duplicates = int(raw_df.duplicated().sum())
    feature_only_duplicates = int(raw_df.duplicated(subset=FEATURE_COLS).sum())

    # Check if any feature-duplicate has conflicting class labels
    dup_feature_groups = raw_df[raw_df.duplicated(subset=FEATURE_COLS, keep=False)]
    conflicting_labels = 0
    if not dup_feature_groups.empty:
        label_nunique = dup_feature_groups.groupby(FEATURE_COLS)[TARGET_COL].nunique()
        conflicting_labels = int((label_nunique > 1).sum())

    # Per-class duplicate breakdown
    dup_mask = raw_df.duplicated(keep="first")
    dup_by_class = raw_df.loc[dup_mask, TARGET_COL].value_counts().to_dict()

    clean_df = raw_df.drop_duplicates(keep="first").reset_index(drop=True)

    le = LabelEncoder()
    y_all = le.fit_transform(clean_df[TARGET_COL].values)
    X_all = clean_df[FEATURE_COLS].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )

    raw_class_counts = raw_df[TARGET_COL].value_counts().to_dict()
    clean_class_counts = clean_df[TARGET_COL].value_counts().to_dict()
    imbalance_ratio = float(
        max(clean_class_counts.values()) / min(clean_class_counts.values())
    )

    quality_report = {
        "raw_samples": int(len(raw_df)),
        "clean_samples": int(len(clean_df)),
        "num_features": len(FEATURE_COLS),
        "num_classes": int(len(le.classes_)),
        "classes": list(le.classes_),
        "missing_values": missing_total,
        "exact_duplicates_removed": exact_duplicates,
        "feature_only_duplicates": feature_only_duplicates,
        "conflicting_duplicate_labels": conflicting_labels,
        "duplicates_by_class": {str(k): int(v) for k, v in dup_by_class.items()},
        "raw_class_counts": {str(k): int(v) for k, v in raw_class_counts.items()},
        "clean_class_counts": {str(k): int(v) for k, v in clean_class_counts.items()},
        "imbalance_ratio_max_to_min": round(imbalance_ratio, 3),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_size_ratio": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }

    return DatasetBundle(
        raw_df=raw_df,
        clean_df=clean_df,
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train,
        y_test=y_test,
        X_all=X_all.reset_index(drop=True),
        y_all=y_all,
        label_encoder=le,
        quality_report=quality_report,
    )
