import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from src.data_gen import generate_lab_dataset

FEATURE_COLS = [
    "lab_number",
    "complexity",
    "attempts",
    "lines_of_code",
    "professor_strictness",
    "is_end_of_semester",
]


def load_or_create_data(path: str = "data/lab_history.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        return generate_lab_dataset()
    return pd.read_csv(path)


def train_model():
    df = load_or_create_data()
    X = df[FEATURE_COLS]
    y = df["duration_minutes"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=4,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_test, y_pred)), 2),
        "r2": round(float(r2_score(y_test, y_pred)), 3),
    }

    eval_df = pd.DataFrame(
        {"actual": y_test.values, "predicted": np.round(y_pred, 1)}
    )

    feature_importance = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=True)

    return model, metrics, eval_df, feature_importance, df


def predict_duration(model, params: dict) -> float:
    input_df = pd.DataFrame([params])[FEATURE_COLS]
    pred = float(model.predict(input_df)[0])
    return round(max(3.0, pred), 1)
