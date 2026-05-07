import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import TARGET_COLUMN, DROP_COLUMNS, TEST_SIZE, RANDOM_STATE


def load_dataset(path):
    """Load the cancer risk dataset from CSV."""
    return pd.read_csv(path)


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate that required columns exist before training."""
    missing = [col for col in [TARGET_COLUMN] + DROP_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def prepare_features_target(df: pd.DataFrame):
    """Remove leakage/id columns and split features/target."""
    validate_dataset(df)
    X = df.drop(columns=[TARGET_COLUMN] + DROP_COLUMNS)
    y = df[TARGET_COLUMN]
    return X, y


def encode_target(y):
    """Encode text labels such as High, Low, Medium into numeric labels."""
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    return y_encoded, label_encoder


def make_train_test_split(X, y_encoded):
    """Create a stratified train/test split so all risk classes are represented."""
    return train_test_split(
        X,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )
