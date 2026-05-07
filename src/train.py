import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from src.config import (
    CATEGORICAL_COLUMNS,
    DATA_PATH,
    FIGURE_DIR,
    FINAL_MODEL_PATH,
    MODEL_DIR,
    REPORT_DIR,
    RANDOM_STATE,
)
from src.data_preprocessing import (
    encode_target,
    load_dataset,
    make_train_test_split,
    prepare_features_target,
)
from src.evaluate import evaluate_model


def build_model(numeric_columns):
    """
    Final selected model.

    Why this model?
    - Overall_Risk_Score is removed to avoid leakage.
    - SMOTE balances the minority High and Low classes.
    - Logistic Regression performed strongly on this dataset, especially for High-risk recall.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("num", StandardScaler(), numeric_columns),
        ]
    )

    model = LogisticRegression(max_iter=2000, C=0.3)

    pipeline = ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
            ("model", model),
        ]
    )
    return pipeline


def train_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_PATH)
    X, y = prepare_features_target(df)
    y_encoded, label_encoder = encode_target(y)

    X_train, X_test, y_train, y_test = make_train_test_split(X, y_encoded)
    numeric_columns = [col for col in X.columns if col not in CATEGORICAL_COLUMNS]

    model = build_model(numeric_columns)
    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test, label_encoder, REPORT_DIR, FIGURE_DIR)

    artifact = {
        "model": model,
        "label_encoder": label_encoder,
        "feature_columns": list(X.columns),
        "target_column": "Risk_Level",
        "removed_columns": ["Patient_ID", "Overall_Risk_Score"],
        "metrics": metrics,
    }
    joblib.dump(artifact, FINAL_MODEL_PATH)

    print("Training completed successfully.")
    print(f"Model saved to: {FINAL_MODEL_PATH}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    if "high_risk_recall" in metrics:
        print(
            f"High-risk recall: {metrics['high_risk_recall']:.4f} "
            f"({metrics['high_risk_correct']}/{metrics['high_risk_total']})"
        )
    return artifact


if __name__ == "__main__":
    train_model()
