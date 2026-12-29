"""Project configuration, constants, paths, and metadata for Dry Bean classification."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_XLSX = DATA_DIR / "DryBeanDataset" / "Dry_Bean_Dataset.xlsx"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS_TUNING = 5
CV_FOLDS_BENCHMARK = 10

TARGET_COL = "Class"

FEATURE_COLS = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]

FEATURE_LABELS_TR = {
    "Area": "Alan (Area)",
    "Perimeter": "Çevre (Perimeter)",
    "MajorAxisLength": "Büyük Eksen Uzunluğu",
    "MinorAxisLength": "Küçük Eksen Uzunluğu",
    "AspectRation": "En-Boy Oranı",
    "Eccentricity": "Dışmerkezlik",
    "ConvexArea": "Dışbükey Alan",
    "EquivDiameter": "Eşdeğer Çap",
    "Extent": "Kaplama Oranı (Extent)",
    "Solidity": "Doluluk (Solidity)",
    "roundness": "Yuvarlaklık (Roundness)",
    "Compactness": "Kompaktlık (Compactness)",
    "ShapeFactor1": "Şekil Faktörü 1",
    "ShapeFactor2": "Şekil Faktörü 2",
    "ShapeFactor3": "Şekil Faktörü 3",
    "ShapeFactor4": "Şekil Faktörü 4",
}

CLASS_NAMES = [
    "BARBUNYA",
    "BOMBAY",
    "CALI",
    "DERMASON",
    "HOROZ",
    "SEKER",
    "SIRA",
]

CLASS_DISPLAY = {
    "BARBUNYA": "Barbunya",
    "BOMBAY": "Bombay",
    "CALI": "Cali",
    "DERMASON": "Dermason",
    "HOROZ": "Horoz",
    "SEKER": "Seker",
    "SIRA": "Sira",
}
