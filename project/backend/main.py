from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

RETENTION_FILE = (
    ROOT / "data" / "processed" / "retention_priorities.csv"
)

FEATURES_FILE = (
    ROOT / "data" / "features" / "customer_features.csv"
)

MODEL_FILE = ROOT / "models" / "future_spend_model.joblib"


# --------------------------------------------------
# APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Customer Lifetime Value & Retention Engine",
    description="Predictive customer analytics and retention prioritisation API",
    version="1.0.0"
)


# --------------------------------------------------
# REQUEST SCHEMAS
# --------------------------------------------------

class CustomerRequest(BaseModel):
    customer_id: float


class BatchRequest(BaseModel):
    customer_ids: list[float] = Field(min_length=1, max_length=1000)


# --------------------------------------------------
# DATA LOADER
# --------------------------------------------------

def load_customers():

    if not RETENTION_FILE.exists():
        raise HTTPException(
            status_code=503,
            detail="Retention data not found. Run python -m src.retention first."
        )

    return pd.read_csv(RETENTION_FILE)


def clean_record(record):
    return {
        key: None if pd.isna(value) else (
            value.item() if hasattr(value, "item") else value
        )
        for key, value in record.items()
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_available": MODEL_FILE.exists(),
        "features_available": FEATURES_FILE.exists(),
        "retention_data_available": RETENTION_FILE.exists()
    }


# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

@app.get("/api/overview")
def overview():

    customers = load_customers()

    segment_counts = (
        customers["Segment"]
        .value_counts()
        .to_dict()
    )

    return {
        "total_customers": int(len(customers)),
        "average_predicted_value": round(
            float(customers["PredictedCLV"].mean()), 2
        ),
        "total_predicted_value": round(
            float(customers["PredictedCLV"].sum()), 2
        ),
        "segments": segment_counts
    }


# --------------------------------------------------
# SINGLE CUSTOMER PREDICTION
# --------------------------------------------------

@app.post("/predict")
def predict(request: CustomerRequest):

    customers = load_customers()

    result = customers[
        customers["CustomerID"] == request.customer_id
    ]

    if result.empty:
        raise HTTPException(
            status_code=404,
            detail="Customer ID not found."
        )

    return clean_record(result.iloc[0].to_dict())


# --------------------------------------------------
# BATCH CUSTOMER SCORING
# --------------------------------------------------

@app.post("/batch_score")
def batch_score(request: BatchRequest):

    customers = load_customers()

    results = customers[
        customers["CustomerID"].isin(request.customer_ids)
    ]

    if results.empty:
        raise HTTPException(
            status_code=404,
            detail="No matching customers found."
        )

    records = [
        clean_record(row)
        for row in results.to_dict(orient="records")
    ]

    return {
        "requested": len(request.customer_ids),
        "matched": len(records),
        "customers": records
    }


# --------------------------------------------------
# CUSTOMER SEGMENTS
# --------------------------------------------------

@app.get("/api/segments")
def segments():

    customers = load_customers()

    summary = (
        customers.groupby("Segment")
        .agg(
            CustomerCount=("CustomerID", "count"),
            AveragePredictedValue=("PredictedCLV", "mean"),
            TotalPredictedValue=("PredictedCLV", "sum")
        )
        .reset_index()
    )

    return summary.round(2).to_dict(orient="records")


# --------------------------------------------------
# RETENTION PRIORITIES
# --------------------------------------------------

@app.get("/api/retention")
def retention():

    customers = load_customers()

    priorities = customers.sort_values(
        "PredictedCLV",
        ascending=False
    )

    return [
        clean_record(row)
        for row in priorities.head(100).to_dict(orient="records")
    ]


# --------------------------------------------------
# CUSTOMER LIST
# --------------------------------------------------

@app.get("/api/customers")
def customer_list():

    customers = load_customers()

    return {
        "total": len(customers),
        "customers": [
            clean_record(row)
            for row in customers.head(100).to_dict(orient="records")
        ]
    }