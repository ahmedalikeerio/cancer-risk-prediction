import joblib
import pandas as pd

from src.config import FINAL_MODEL_PATH


def load_model(model_path=FINAL_MODEL_PATH):
    """Load trained model artifact."""
    return joblib.load(model_path)


def predict_dataframe(df: pd.DataFrame, model_path=FINAL_MODEL_PATH):
    """Predict Risk_Level for a dataframe."""
    artifact = load_model(model_path)
    model = artifact["model"]
    label_encoder = artifact["label_encoder"]
    feature_columns = artifact["feature_columns"]

    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for prediction: {missing}")

    X = df[feature_columns]
    pred_encoded = model.predict(X)
    pred_labels = label_encoder.inverse_transform(pred_encoded)

    output = df.copy()
    output["Predicted_Risk_Level"] = pred_labels

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        for idx, class_name in enumerate(label_encoder.classes_):
            output[f"Probability_{class_name}"] = probabilities[:, idx]

    return output


def predict_single(input_dict: dict, model_path=FINAL_MODEL_PATH):
    """Predict Risk_Level for one patient record."""
    df = pd.DataFrame([input_dict])
    return predict_dataframe(df, model_path).iloc[0].to_dict()
