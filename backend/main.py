from pathlib import Path
from typing import Optional, Any

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ==========================================
# PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

FEATURES_FILE = ROOT / "data" / "features" / "customer_features.csv"
RETENTION_FILE = ROOT / "data" / "processed" / "retention_priorities.csv"
MODEL_FILE = ROOT / "models" / "future_spend_model.joblib"


# ==========================================
# APPLICATION
# ==========================================

app = FastAPI(
    title="CLV Intelligence API",
    description="Customer Lifetime Value Prediction and Retention Analytics",
    version="3.0.0"
)


# ==========================================
# REQUEST MODELS
# ==========================================

class CustomerRequest(BaseModel):
    customer_id: str


class BatchRequest(BaseModel):
    customer_ids: Optional[list[str]] = Field(
        default=None, max_length=5000
    )


# ==========================================
# UTILITIES
# ==========================================

def normalize_id(value):

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


def safe_json(value):

    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


# ==========================================
# LOAD CUSTOMER DATA
# ==========================================

def load_features():

    if not FEATURES_FILE.exists():

        raise HTTPException(
            status_code=503,
            detail=f"Dataset not found: {FEATURES_FILE}"
        )

    try:

        df = pd.read_csv(FEATURES_FILE)

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Dataset loading error: {e}"
        )

    if "CustomerID" not in df.columns:

        raise HTTPException(
            status_code=500,
            detail="CustomerID column missing."
        )

    df["CustomerID"] = df["CustomerID"].apply(normalize_id)

    return df


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_model():

    if not MODEL_FILE.exists():

        raise HTTPException(
            status_code=503,
            detail="future_spend_model.joblib not found."
        )

    try:

        saved = joblib.load(MODEL_FILE)

        if isinstance(saved, dict) and "model" in saved:

            model = saved["model"]

            columns = (
                saved.get("feature_columns")
                or saved.get("features")
                or []
            )

            model_name = saved.get(
                "model_name",
                type(model).__name__
            )

            target = saved.get(
                "target",
                "FutureSpend3M"
            )

        else:

            model = saved

            columns = list(
                getattr(model, "feature_names_in_", [])
            )

            model_name = type(model).__name__

            target = "FutureSpend3M"

        if not columns:

            columns = list(
                getattr(model, "feature_names_in_", [])
            )

        if not columns:

            raise HTTPException(
                status_code=500,
                detail="Model feature columns unavailable."
            )

        return {
            "model": model,
            "feature_columns": list(columns),
            "model_name": model_name,
            "target": target
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Model loading failed: {e}"
        )


# ==========================================
# MODEL INPUT PREPARATION
# ==========================================

def prepare_input(df, bundle):

    columns = bundle["feature_columns"]

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:

        raise HTTPException(
            status_code=422,
            detail=f"Missing model features: {missing}"
        )

    X = df[columns].copy()

    for col in columns:

        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Use existing customer dataset for imputation.
    medians = {}

    for col in columns:

        medians[col] = X[col].median()

    X = X.fillna(
        pd.Series(medians)
    )

    X = X.fillna(0)

    return X


# ==========================================
# ACTUAL MODEL PREDICTION
# ==========================================

def predict_values(df, bundle):

    X = prepare_input(df, bundle)

    try:

        predictions = bundle["model"].predict(X)

        predictions = np.asarray(
            predictions,
            dtype=float
        ).reshape(-1)

        if len(predictions) != len(df):

            raise ValueError(
                "Unexpected prediction count."
            )

        predictions = np.maximum(
            predictions,
            0
        )

        return predictions

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {e}"
        )


# ==========================================
# CUSTOMER SEGMENTATION
# ==========================================

def add_segments(df):

    if df.empty:
        return df

    if "PredictedFutureSpend3M" not in df.columns:
        return df

    out = df.copy()

    values = pd.to_numeric(
        out["PredictedFutureSpend3M"],
        errors="coerce"
    ).fillna(0)

    ranks = values.rank(
        method="first",
        ascending=False,
        pct=True
    )

    out["Segment"] = np.select(

        [
            ranks <= 0.10,
            ranks <= 0.30,
            ranks <= 0.60
        ],

        [
            "Platinum",
            "Gold",
            "Silver"
        ],

        default="At-Risk / Low Yield"
    )

    actions = {

        "Platinum":
        "VIP loyalty rewards and exclusive offers",

        "Gold":
        "Personalised bundles and repeat-purchase incentives",

        "Silver":
        "Product discovery and engagement offers",

        "At-Risk / Low Yield":
        "Reactivation offers and win-back communication"

    }

    out["RetentionAction"] = out["Segment"].map(actions)

    recency = pd.to_numeric(
        out.get(
            "RecencyDays",
            pd.Series(0, index=out.index)
        ),
        errors="coerce"
    ).fillna(0).clip(0, 180)

    out["OpportunityScore"] = (

        (
            values.rank(pct=True) * 0.65
            +
            (recency / 180) * 0.35
        ) * 100

    ).round(1)

    out["PredictionHorizon"] = "3 months"

    return out


# ==========================================
# SCORE ALL EXISTING CUSTOMERS
# ==========================================

def score_all():

    df = load_features()

    bundle = load_model()

    df["PredictedFutureSpend3M"] = predict_values(
        df,
        bundle
    )

    return add_segments(df)


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {
        "message": "CLV Intelligence API Running",
        "version": "3.0.0",
        "docs": "/docs"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {

        "status": "ok",

        "dataset_available":
        FEATURES_FILE.exists(),

        "model_available":
        MODEL_FILE.exists()

    }


# ==========================================
# MODEL INFORMATION
# ==========================================

@app.get("/api/model")
def model_info():

    bundle = load_model()

    return {

        "model_name": bundle["model_name"],

        "target": bundle["target"],

        "feature_count":
        len(bundle["feature_columns"]),

        "features":
        bundle["feature_columns"],

        "horizon": "3 months"

    }


# ==========================================
# OVERVIEW
# ==========================================

@app.get("/api/overview")
def overview():

    df = score_all()

    return safe_json({

        "total_customers": len(df),

        "total_predicted_spend":
        df["PredictedFutureSpend3M"].sum(),

        "average_predicted_spend":
        df["PredictedFutureSpend3M"].mean(),

        "segments":
        df["Segment"].value_counts().to_dict()

    })


# ==========================================
# ALL CUSTOMER PREDICTIONS
# ==========================================

@app.get("/api/customers")
def customers(limit: int = 5000):

    df = score_all()

    limit = max(1, min(limit, 10000))

    return safe_json(
        df.head(limit).to_dict("records")
    )


# ==========================================
# SEGMENT ANALYSIS
# ==========================================

@app.get("/api/segments")
def segments():

    df = score_all()

    result = df.groupby("Segment").agg(

        Customers=("CustomerID", "count"),

        PredictedSpend=(
            "PredictedFutureSpend3M",
            "sum"
        )

    ).reset_index()

    return safe_json(
        result.to_dict("records")
    )


# ==========================================
# RETENTION PRIORITIES
# ==========================================

@app.get("/api/retention")
def retention():

    df = score_all()

    return safe_json(
        df.to_dict("records")
    )


# ==========================================
# INDIVIDUAL CUSTOMER PREDICTION
# ==========================================

@app.post("/predict")
def predict_customer(request: CustomerRequest):

    customer_id = normalize_id(
        request.customer_id
    )

    df = load_features()

    customer = df[
        df["CustomerID"] == customer_id
    ]

    if customer.empty:

        raise HTTPException(
            status_code=404,
            detail="Customer not found."
        )

    bundle = load_model()

    prediction = predict_values(
        customer,
        bundle
    )[0]

    result = customer.copy()

    result["PredictedFutureSpend3M"] = prediction

    result = add_segments(result)

    output = result.iloc[0].to_dict()

    output["model_name"] = bundle["model_name"]

    return safe_json(output)


# ==========================================
# BATCH PREDICTION
# ==========================================

@app.post("/batch_score")
def batch_score(request: BatchRequest):

    if not request.customer_ids:

        raise HTTPException(
            status_code=422,
            detail="Provide customer_ids."
        )

    df = load_features()

    ids = [
        normalize_id(x)
        for x in request.customer_ids
    ]

    selected = df[
        df["CustomerID"].isin(ids)
    ].copy()

    if selected.empty:

        return {
            "requested": len(ids),
            "matched": 0,
            "customers": []
        }

    bundle = load_model()

    selected["PredictedFutureSpend3M"] = predict_values(
        selected,
        bundle
    )

    selected = add_segments(selected)

    return safe_json({

        "requested": len(ids),

        "matched": len(selected),

        "customers":
        selected.to_dict("records")

    })