from pathlib import Path
import joblib
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURES_FILE = ROOT / "data" / "features" / "customer_features.csv"
MODEL_FILE = ROOT / "models" / "future_spend_model.joblib"

OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "retention_priorities.csv"


# --------------------------------------------------
# LOAD CUSTOMER DATA AND MODEL
# --------------------------------------------------

def load_resources():

    if not FEATURES_FILE.exists():
        raise FileNotFoundError("Customer features file is missing.")

    if not MODEL_FILE.exists():
        raise FileNotFoundError("Trained model is missing.")

    customers = pd.read_csv(FEATURES_FILE)
    bundle = joblib.load(MODEL_FILE)

    return customers, bundle


# --------------------------------------------------
# PREDICT CUSTOMER VALUE
# --------------------------------------------------

def predict_customer_value(customers, bundle):

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    missing = [
        col for col in feature_columns
        if col not in customers.columns
    ]

    if missing:
        raise ValueError(f"Missing model features: {missing}")

    X = customers[feature_columns].copy()

    predictions = model.predict(X)

    customers["PredictedCLV"] = predictions.clip(min=0)

    return customers


# --------------------------------------------------
# CUSTOMER SEGMENTATION
# --------------------------------------------------

def assign_segments(customers):

    customers = customers.copy()

    # Highest predicted spend receives the highest rank.
    rank = customers["PredictedCLV"].rank(
        method="first",
        ascending=False,
        pct=True
    )

    customers["Segment"] = "At-Risk / Low Yield"

    customers.loc[rank <= 0.30, "Segment"] = "Silver"
    customers.loc[rank <= 0.10, "Segment"] = "Platinum"

    # Correct Gold range: next 20%.
    customers.loc[
        (rank > 0.10) & (rank <= 0.30),
        "Segment"
    ] = "Gold"

    # Platinum: top 10%, Gold: next 20%,
    # Silver: next 30%, bottom 40%: At-Risk / Low Yield.
    customers.loc[
        (rank > 0.30) & (rank <= 0.60),
        "Segment"
    ] = "Silver"

    return customers


# --------------------------------------------------
# RETENTION RECOMMENDATIONS
# --------------------------------------------------

def generate_recommendations(customers):

    def recommendation(row):

        recency = row["RecencyDays"]
        frequency = row["PurchaseFrequency"]
        segment = row["Segment"]

        if recency >= 180:
            return "Re-engagement campaign and feedback"

        if segment == "Platinum":
            return "VIP loyalty rewards and exclusive offers"

        if segment == "Gold":
            return "Personalised offers and loyalty benefits"

        if segment == "Silver":
            return "Product recommendations and repeat-purchase offers"

        if frequency <= 1:
            return "First-to-second purchase incentive"

        return "Low-cost reactivation and engagement"

    customers["RetentionAction"] = customers.apply(
        recommendation,
        axis=1
    )

    return customers


# --------------------------------------------------
# RUN RETENTION ENGINE
# --------------------------------------------------

def main():

    print("\nLoading customer data...")

    customers, bundle = load_resources()

    print("Customers loaded:", len(customers))

    print("\nPredicting future customer spend...")

    customers = predict_customer_value(customers, bundle)

    print("\nAssigning customer segments...")

    customers = assign_segments(customers)

    print("\nGenerating retention recommendations...")

    customers = generate_recommendations(customers)

    customers = customers.sort_values(
        "PredictedCLV",
        ascending=False
    )

    customers.to_csv(OUTPUT_FILE, index=False)

    print("\nCUSTOMER SEGMENT SUMMARY")
    print("==============================")

    print(
        customers["Segment"]
        .value_counts()
        .to_string()
    )

    print("\nTOP 10 PRIORITY CUSTOMERS")

    print(
        customers[
            [
                "CustomerID",
                "PredictedCLV",
                "Segment",
                "RetentionAction"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nRetention engine completed successfully!")
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()