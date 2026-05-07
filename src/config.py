from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "cancer-risk-factors.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

TARGET_COLUMN = "Risk_Level"
DROP_COLUMNS = [
    "Patient_ID",              # identifier, not a predictive feature
    "Overall_Risk_Score",      # removed to prevent data leakage
]
CATEGORICAL_COLUMNS = ["Cancer_Type"]
TEST_SIZE = 0.10
RANDOM_STATE = 42
FINAL_MODEL_PATH = MODEL_DIR / "final_smote_logistic_model.pkl"
METRICS_PATH = REPORT_DIR / "metrics.json"
