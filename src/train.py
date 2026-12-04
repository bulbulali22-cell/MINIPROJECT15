from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURES_FILE = PROJECT_ROOT / "data" / "features" / "customer_features.csv"

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "FutureSpend3M"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_data():

    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURES_FILE}"
        )

    df = pd.read_csv(FEATURES_FILE)

    if TARGET not in df.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    print("Dataset shape:", df.shape)

    return df


# --------------------------------------------------
# 3. PREPARE FEATURES
# --------------------------------------------------

def prepare_data(df):

    X = df.drop(columns=["CustomerID", TARGET])
    y = pd.to_numeric(df[TARGET], errors="coerce")

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([float("inf"), float("-inf")], float("nan"))

    valid = y.notna() & (y >= 0)

    X = X.loc[valid].copy()
    y = y.loc[valid].copy()

    if X.empty:
        raise ValueError("No valid training records found.")

    return X, y


# --------------------------------------------------
# 4. DEFINE MODELS
# --------------------------------------------------

def get_models():

    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
    }


# --------------------------------------------------
# 5. TRAIN AND EVALUATE
# --------------------------------------------------

def main():

    df = load_data()
    X, y = prepare_data(df)

    if len(X) < 10:
        raise ValueError("Not enough records for training.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("\nTraining rows:", len(X_train))
    print("Testing rows:", len(X_test))

    models = get_models()

    results = []
    trained_models = {}

    for name, estimator in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        predictions = predictions.clip(min=0)

        mae = mean_absolute_error(y_test, predictions)

        rmse = mean_squared_error(
            y_test, predictions
        ) ** 0.5

        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        trained_models[name] = pipeline

        print(f"{name} completed.")
        print(f"MAE:  {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2:   {r2:.4f}")

    # --------------------------------------------------
    # 6. COMPARE MODELS
    # --------------------------------------------------

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="RMSE",
        ascending=True
    )

    print("\nMODEL COMPARISON")
    print("==============================")
    print(comparison.round(4).to_string(index=False))

    comparison.to_csv(
        MODELS_DIR / "model_comparison.csv",
        index=False
    )

    best_name = comparison.iloc[0]["Model"]
    best_model = trained_models[best_name]

    print("\nBest model:", best_name)

    # --------------------------------------------------
    # 7. SAVE BEST MODEL
    # --------------------------------------------------

    model_path = MODELS_DIR / "future_spend_model.joblib"

    joblib.dump(
        {
            "model": best_model,
            "feature_columns": list(X.columns),
            "target": TARGET,
            "model_name": best_name,
            "prediction_horizon": "3 months"
        },
        model_path
    )

    # Save metrics separately
    metrics = comparison.to_dict(orient="records")

    with open(MODELS_DIR / "model_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    # --------------------------------------------------
    # 8. SAMPLE PREDICTIONS
    # --------------------------------------------------

    predictions = best_model.predict(X_test)

    sample = pd.DataFrame({
        "ActualSpend": y_test,
        "PredictedSpend": predictions.clip(min=0)
    })

    print("\nSAMPLE PREDICTIONS")
    print(sample.head(10).round(2).to_string(index=False))

    print("\n================================")
    print("MODEL TRAINING COMPLETED")
    print("Best model:", best_name)
    print("Saved:", model_path)
    print("================================")


if __name__ == "__main__":
    main()