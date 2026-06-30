"""
surrogate_model.py

Trains fast XGBoost regression surrogates that predict antenna performance
(bandwidth %, gain dBi) directly from design parameters (W, L, h, eps_r), bypassing
the need to run a full EM simulation for every candidate design evaluated during
PSO search. Also runs SHAP analysis to explain which design parameters drive
bandwidth and gain -- the same explainability angle used in DNS-over-QUIC traffic
fingerprinting (XGBoost + SHAP, 90-95% accuracy) is applied here to RF design.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

FEATURES = ["W", "L", "h", "eps_r"]
TARGETS = ["bandwidth_pct", "gain_dbi", "resonant_freq_ghz"]


def train_surrogates(df: pd.DataFrame, save_dir: str = "."):
    X = df[FEATURES]
    results = {}
    models = {}

    for target in TARGETS:
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        results[target] = {"r2": r2, "mae": mae}
        models[target] = model
        joblib.dump(model, f"{save_dir}/surrogate_{target}.joblib")
        print(f"[{target}] R2={r2:.4f}  MAE={mae:.4f}")

    return models, results


def explain_with_shap(models: dict, df: pd.DataFrame, target: str, save_dir: str = "."):
    X = df[FEATURES]
    model = models[target]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    # Mean absolute SHAP value per feature -> global importance ranking
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    importance = pd.Series(mean_abs_shap, index=FEATURES).sort_values(ascending=False)
    importance.to_csv(f"{save_dir}/shap_importance_{target}.csv")
    print(f"\nSHAP feature importance for {target}:")
    print(importance)
    return shap_values, importance


if __name__ == "__main__":
    df = pd.read_csv("antenna_dataset.csv")
    models, results = train_surrogates(df)
    for target in TARGETS:
        explain_with_shap(models, df, target)
