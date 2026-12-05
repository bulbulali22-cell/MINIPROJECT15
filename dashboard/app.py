import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = ROOT / "data" / "features" / "customer_features.csv"

MODEL_FILE = ROOT / "models" / "future_spend_model.joblib"

RETENTION_FILE = ROOT / "data" / "processed" / "retention_priorities.csv"

API = os.getenv(
    "CLV_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


st.set_page_config(
    page_title="CLV Intelligence",
    page_icon="✦",
    layout="wide"
)


# ==========================================
# DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

.stApp {
    background:
    radial-gradient(ellipse at 80% 0%, #142e49, transparent 40%),
    linear-gradient(135deg,#07101c,#0b1728);

    color:#edf4ff;
}

[data-testid="stSidebar"] {
    background:#0d1a2b;
}

.block-container {
    max-width:1500px;
    padding-top:2rem;
}

h1,h2,h3 {
    font-family:'Manrope',sans-serif;
    color:#f3f7ff !important;
}

.hero {
    padding:32px;
    border-radius:22px;
    background:linear-gradient(120deg,#173c5c,#1c3152);
    border:1px solid #315878;
    margin-bottom:25px;
}

.eyebrow {
    color:#48d6e5;
    letter-spacing:3px;
    font-weight:800;
    font-size:12px;
}

.metric-card {
    background:linear-gradient(145deg,#15273e,#0f1d2f);
    border:1px solid #263b54;
    border-radius:15px;
    padding:18px;
    min-height:115px;
}

.metric-label {
    color:#9aabc2;
    font-size:12px;
    font-weight:700;
}

.metric-value {
    color:#ffffff;
    font-size:25px;
    font-weight:800;
    margin-top:10px;
}

.metric-note {
    color:#91a5bd;
    font-size:12px;
}

.stButton button,
.stDownloadButton button {
    background:linear-gradient(100deg,#35c8d8,#659cff);
    color:#071522;
    border:0;
    border-radius:9px;
    font-weight:800;
}

hr {
    border-color:#263b54;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HELPERS
# ==========================================

def read_csv(path):

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def money(value):

    try:

        value = float(value)

        if not np.isfinite(value):
            return "—"

        if abs(value) >= 1000000:
            return f"₹{value/1000000:.2f}M"

        if abs(value) >= 100000:
            return f"₹{value/100000:.2f}L"

        return f"₹{value:,.0f}"

    except (TypeError, ValueError):
        return "—"


def number(value):

    try:

        return f"{float(value):,.1f}"

    except (TypeError, ValueError):
        return "—"


def metric(label, value, note=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def style_fig(fig, height=370):

    fig.update_layout(

        template="plotly_dark",

        height=height,

        paper_bgcolor="rgba(0,0,0,0)",

        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            color="#dce8f7",
            family="DM Sans"
        ),

        margin=dict(
            l=15,
            r=15,
            t=45,
            b=15
        )

    )

    return fig


def normalize_id(value):

    value = str(value).strip()

    return value[:-2] if value.endswith(".0") else value


def api_request(method, path, payload=None):

    try:

        response = requests.request(
            method,
            f"{API}{path}",
            json=payload,
            timeout=60
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:

        return {"_error": str(e)}


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_FILE.exists():
        return None

    saved = joblib.load(MODEL_FILE)

    if isinstance(saved, dict) and "model" in saved:

        model = saved["model"]

        columns = (
            saved.get("feature_columns")
            or saved.get("features")
            or []
        )

        name = saved.get(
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

        name = type(model).__name__

        target = "FutureSpend3M"

    if not columns:

        columns = list(
            getattr(model, "feature_names_in_", [])
        )

    if not columns:
        return None

    return {
        "model": model,
        "columns": list(columns),
        "name": name,
        "target": target
    }


# ==========================================
# MODEL SCORING
# ==========================================

def score_customers(df, bundle):

    if df.empty or bundle is None:
        return pd.DataFrame()

    columns = bundle["columns"]

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:
        return pd.DataFrame()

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

    X = X.fillna(
        X.median(numeric_only=True)
    ).fillna(0)

    try:

        predictions = bundle["model"].predict(X)

        result = df.copy()

        result["PredictedFutureSpend3M"] = np.maximum(
            np.asarray(predictions, dtype=float).reshape(-1),
            0
        )

        return add_segments(result)

    except Exception as e:

        st.error(f"Model prediction error: {e}")

        return pd.DataFrame()


# ==========================================
# CUSTOMER SEGMENTS
# ==========================================

def add_segments(df):

    if df.empty:
        return df

    values = pd.to_numeric(
        df["PredictedFutureSpend3M"],
        errors="coerce"
    ).fillna(0)

    ranks = values.rank(
        method="first",
        ascending=False,
        pct=True
    )

    df = df.copy()

    df["Segment"] = np.select(

        [
            ranks <= .10,
            ranks <= .30,
            ranks <= .60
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
        "Reactivation offer and win-back communication"

    }

    df["RetentionAction"] = df["Segment"].map(actions)

    recency = pd.to_numeric(
        df.get(
            "RecencyDays",
            pd.Series(0, index=df.index)
        ),
        errors="coerce"
    ).fillna(0).clip(0, 180)

    df["OpportunityScore"] = (

        (
            values.rank(pct=True) * .65
            +
            recency / 180 * .35
        ) * 100

    ).round(1)

    return df


# ==========================================
# LOAD EXISTING DATA
# ==========================================

features = read_csv(FEATURES_FILE)

if not features.empty:

    features["CustomerID"] = (
        features["CustomerID"]
        .apply(normalize_id)
    ) if "CustomerID" in features.columns else None

bundle = None

try:

    bundle = load_model()

except Exception as e:

    st.error(f"Model loading error: {e}")


# ==========================================
# SCORE EXISTING CUSTOMERS
# ==========================================

with st.spinner("Loading customer intelligence..."):

    scored = score_customers(
        features,
        bundle
    )


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## ✦ CLV Intelligence")

    st.caption("CUSTOMER VALUE & RETENTION PLATFORM")

    st.divider()

    page = st.radio(

        "WORKSPACE",

        [
            "Overview",
            "CLV Predictions",
            "Customer 360",
            "RFM Analytics",
            "Retention Studio",
            "Revenue Intelligence",
            "Data & Model"
        ]

    )

    API = st.text_input(
        "FastAPI URL",
        value=API
    ).strip().rstrip("/")

    st.divider()

    st.caption("PS 130 · Customer Analytics")

    st.caption("Predictive modelling • RFM • Retention")


# ==========================================
# HERO
# ==========================================

st.markdown("""
<div class="hero">

<div class="eyebrow">
PREDICTIVE CUSTOMER INTELLIGENCE
</div>

<h1>Understand customers. Predict value. Retain smarter.</h1>

<p>
Explore customer behaviour, forecast three-month future spend
using machine learning, identify valuable customers and
prioritise retention strategies.
</p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# CONNECTION STATUS
# ==========================================

health = api_request("GET", "/health")

c1, c2 = st.columns([1, 3])

with c1:

    if isinstance(health, dict) and health.get("status") == "ok":

        st.success("API Connected")

    else:

        st.warning("API Offline · Local mode")


with c2:

    st.caption(
        f"Customers: {len(features):,} | "
        f"Model: {'Loaded' if bundle else 'Unavailable'} | "
        f"Scored: {len(scored):,}"
    )


# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.header("Executive Overview")

    total = (
        scored["PredictedFutureSpend3M"].sum()
        if not scored.empty else 0
    )

    average = (
        scored["PredictedFutureSpend3M"].mean()
        if not scored.empty else 0
    )

    historical = (
        pd.to_numeric(features["TotalSpend"], errors="coerce").sum()
        if "TotalSpend" in features.columns else 0
    )

    repeat_rate = None

    if "PurchaseFrequency" in features.columns and not features.empty:

        repeat_rate = (
            pd.to_numeric(
                features["PurchaseFrequency"],
                errors="coerce"
            ) > 1
        ).mean() * 100

    k = st.columns(5)

    with k[0]:
        metric("TOTAL CUSTOMERS", number(len(features)), "Existing customer records")

    with k[1]:
        metric("MODEL SCORED", number(len(scored)), "Model predictions")

    with k[2]:
        metric("PREDICTED SPEND · 3M", money(total), "Aggregate forecast")

    with k[3]:
        metric("AVERAGE FORECAST", money(average), "Per customer")

    with k[4]:
        metric(
            "REPEAT RATE",
            f"{repeat_rate:.1f}%" if repeat_rate is not None else "—",
            "Repeat customers"
        )

    left, right = st.columns(2)

    with left:

        st.subheader("Future Spend Distribution")

        if not scored.empty:

            fig = px.histogram(
                scored,
                x="PredictedFutureSpend3M",
                nbins=35,
                color_discrete_sequence=["#48d6e5"]
            )

            st.plotly_chart(
                style_fig(fig),
                use_container_width=True
            )

        else:

            st.warning("Predictions unavailable. Check model and features.")

    with right:

        st.subheader("Customer Segmentation")

        if not scored.empty:

            counts = scored["Segment"].value_counts().reset_index()

            counts.columns = ["Segment", "Customers"]

            fig = px.pie(
                counts,
                names="Segment",
                values="Customers",
                hole=.65,
                color="Segment",
                color_discrete_map={
                    "Platinum": "#58D6B9",
                    "Gold": "#78A9FF",
                    "Silver": "#B69CFF",
                    "At-Risk / Low Yield": "#FFB86B"
                }
            )

            st.plotly_chart(
                style_fig(fig),
                use_container_width=True
            )

    st.subheader("Top Valuable Customers")

    if not scored.empty:

        top = scored.nlargest(
            10,
            "PredictedFutureSpend3M"
        )

        cols = [
            c for c in [
                "CustomerID",
                "PredictedFutureSpend3M",
                "Segment",
                "OpportunityScore"
            ]
            if c in top.columns
        ]

        st.dataframe(
            top[cols],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Customer Report",
            scored.to_csv(index=False),
            "customer_report.csv",
            "text/csv"
        )

    st.subheader("Historical vs Predicted Revenue")

    a, b = st.columns(2)

    with a:
        metric("HISTORICAL REVENUE", money(historical), "Existing customer spend")

    with b:
        metric("FUTURE SPEND FORECAST", money(total), "Next three months")


# ==========================================
# CLV PREDICTIONS
# ==========================================

elif page == "CLV Predictions":

    st.header("CLV Prediction Workspace")

    st.caption(
        "Predict future customer spend using the trained regression model."
    )

    m = st.columns(3)

    with m[0]:
        metric(
            "ACTIVE MODEL",
            bundle["name"] if bundle else "Unavailable",
            "Trained estimator"
        )

    with m[1]:
        metric("FORECAST HORIZON", "3 Months", "FutureSpend3M")

    with m[2]:
        metric(
            "MODEL FEATURES",
            number(len(bundle["columns"]) if bundle else 0),
            "Required inputs"
        )

    st.divider()

    st.subheader("Individual Customer Prediction")

    cid = st.text_input(
        "Enter Customer ID",
        placeholder="Enter an existing CustomerID"
    )

    if st.button("Generate Prediction", type="primary"):

        cid = normalize_id(cid)

        if not cid:

            st.error("Enter a Customer ID.")

        else:

            with st.spinner("Running trained ML model..."):

                result = api_request(
                    "POST",
                    "/predict",
                    {"customer_id": cid}
                )

            if "_error" in result:

                if not scored.empty:

                    match = scored[
                        scored["CustomerID"] == cid
                    ]

                    if not match.empty:

                        result = match.iloc[0].to_dict()

                    else:

                        st.error(result["_error"])

                else:

                    st.error(result["_error"])

            if "_error" not in result:

                st.session_state["prediction"] = result

    result = st.session_state.get("prediction")

    if isinstance(result, dict):

        st.success("Prediction generated successfully.")

        p = st.columns(3)

        with p[0]:

            metric(
                "PREDICTED FUTURE SPEND",
                money(result.get("PredictedFutureSpend3M")),
                "Next 3 months"
            )

        with p[1]:

            metric(
                "CUSTOMER SEGMENT",
                str(result.get("Segment", "—")),
                "Predicted value tier"
            )

        with p[2]:

            metric(
                "OPPORTUNITY SCORE",
                number(result.get("OpportunityScore")),
                "Priority score / 100"
            )

        st.subheader("Prediction Details")

        st.json(result)

        st.download_button(
            "Download Prediction",
            pd.DataFrame([result]).to_csv(index=False),
            "customer_prediction.csv",
            "text/csv"
        )

    st.divider()

    st.subheader("Batch Prediction")

    uploaded = st.file_uploader(
        "Upload CSV containing CustomerID",
        type=["csv"]
    )

    if uploaded:

        try:

            batch = pd.read_csv(uploaded)

            st.dataframe(
                batch.head(10),
                use_container_width=True
            )

            id_col = next(
                (
                    c for c in batch.columns
                    if str(c).lower().replace("_", "") == "customerid"
                ),
                None
            )

            if not id_col:

                st.error("CustomerID column missing.")

            elif st.button("Score Batch Customers"):

                ids = (
                    batch[id_col]
                    .dropna()
                    .apply(normalize_id)
                    .unique()
                    .tolist()[:5000]
                )

                response = api_request(
                    "POST",
                    "/batch_score",
                    {"customer_ids": ids}
                )

                if "_error" in response and not scored.empty:

                    local = scored[
                        scored["CustomerID"].isin(ids)
                    ]

                    result_df = local

                elif "_error" not in response:

                    result_df = pd.DataFrame(
                        response["customers"]
                    )

                else:

                    st.error(response["_error"])
                    result_df = pd.DataFrame()

                if not result_df.empty:

                    st.success(
                        f"{len(result_df)} customers scored."
                    )

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Batch Results",
                        result_df.to_csv(index=False),
                        "batch_predictions.csv",
                        "text/csv"
                    )

        except Exception as e:

            st.error(str(e))


# ==========================================
# CUSTOMER 360
# ==========================================

elif page == "Customer 360":

    st.header("Customer 360")

    if features.empty or "CustomerID" not in features.columns:

        st.error("Customer dataset unavailable.")

    else:

        search = st.text_input("Search Customer ID")

        matches = features[
            features["CustomerID"].str.contains(
                search,
                case=False,
                regex=False
            )
        ]["CustomerID"].unique().tolist()

        if matches:

            cid = st.selectbox(
                "Select Customer",
                matches
            )

            original = features[
                features["CustomerID"] == cid
            ].iloc[0].to_dict()

            prediction = {}

            if not scored.empty:

                match = scored[
                    scored["CustomerID"] == cid
                ]

                if not match.empty:

                    prediction = match.iloc[0].to_dict()

            profile = {
                **original,
                **prediction
            }

            k = st.columns(5)

            fields = [

                ("HISTORICAL SPEND", money(profile.get("TotalSpend"))),

                ("PREDICTED SPEND", money(profile.get("PredictedFutureSpend3M"))),

                ("FREQUENCY", number(profile.get("PurchaseFrequency"))),

                ("RECENCY", f"{number(profile.get('RecencyDays'))} days"),

                ("AVERAGE ORDER", money(profile.get("AverageOrderValue")))

            ]

            for box, (label, value) in zip(k, fields):

                with box:

                    metric(label, value)

            st.subheader("Customer Behaviour")

            chart_fields = {

                "Total Spend": "TotalSpend",

                "Purchase Frequency": "PurchaseFrequency",

                "Unique Products": "UniqueProducts",

                "Average Order Value": "AverageOrderValue",

                "Predicted Spend": "PredictedFutureSpend3M"

            }

            rows = []

            for label, col in chart_fields.items():

                value = pd.to_numeric(
                    pd.Series([profile.get(col)]),
                    errors="coerce"
                ).iloc[0]

                if pd.notna(value):

                    rows.append({
                        "Metric": label,
                        "Value": value
                    })

            if rows:

                fig = px.bar(
                    pd.DataFrame(rows),
                    x="Metric",
                    y="Value",
                    color="Metric"
                )

                st.plotly_chart(
                    style_fig(fig),
                    use_container_width=True
                )

            with st.expander("Complete Customer Record"):

                st.json(profile)

            st.download_button(
                "Download Customer Profile",
                pd.DataFrame([profile]).to_csv(index=False),
                f"customer_{cid}.csv"
            )

        else:

            st.info("No matching customer.")


# ==========================================
# RFM ANALYTICS
# ==========================================

elif page == "RFM Analytics":

    st.header("RFM Analytics")

    required = [
        "RecencyDays",
        "PurchaseFrequency",
        "TotalSpend"
    ]

    if not all(c in features.columns for c in required):

        st.warning(
            f"Required columns: {required}"
        )

    else:

        rfm = features.copy()

        for col in required:

            rfm[col] = pd.to_numeric(
                rfm[col],
                errors="coerce"
            )

        k = st.columns(3)

        with k[0]:

            metric(
                "AVERAGE RECENCY",
                f"{rfm['RecencyDays'].mean():.1f} days"
            )

        with k[1]:

            metric(
                "AVERAGE FREQUENCY",
                number(rfm["PurchaseFrequency"].mean())
            )

        with k[2]:

            metric(
                "TOTAL MONETARY VALUE",
                money(rfm["TotalSpend"].sum())
            )

        left, right = st.columns(2)

        with left:

            fig = px.scatter(
                rfm,
                x="RecencyDays",
                y="PurchaseFrequency",
                size="TotalSpend",
                color="TotalSpend",
                hover_data=["CustomerID"],
                title="Recency vs Frequency"
            )

            st.plotly_chart(
                style_fig(fig),
                use_container_width=True
            )

        with right:

            fig = px.histogram(
                rfm,
                x="TotalSpend",
                nbins=35,
                title="Monetary Distribution"
            )

            st.plotly_chart(
                style_fig(fig),
                use_container_width=True
            )

        if not scored.empty:

            joined = rfm.merge(
                scored[
                    [
                        "CustomerID",
                        "PredictedFutureSpend3M",
                        "Segment"
                    ]
                ],
                on="CustomerID",
                how="left"
            )

            fig = px.scatter(
                joined,
                x="RecencyDays",
                y="PredictedFutureSpend3M",
                color="Segment",
                hover_data=["CustomerID"],
                title="Recency vs Predicted Customer Value"
            )

            st.plotly_chart(
                style_fig(fig),
                use_container_width=True
            )

        st.subheader("RFM Customer Table")

        st.dataframe(
            rfm,
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# RETENTION STUDIO
# ==========================================

elif page == "Retention Studio":

    st.header("Retention Studio")

    st.caption(
        "Prioritise customers using predicted value and a rule-based opportunity score."
    )

    if scored.empty:

        st.warning("Customer predictions unavailable.")

    else:

        segments = sorted(
            scored["Segment"].dropna().unique().tolist()
        )

        selected = st.multiselect(
            "Select Customer Segments",
            segments,
            default=segments
        )

        worklist = scored[
            scored["Segment"].isin(selected)
        ].copy()

        worklist = worklist.sort_values(
            "OpportunityScore",
            ascending=False
        )

        k = st.columns(4)

        with k[0]:

            metric(
                "CUSTOMERS",
                number(len(worklist))
            )

        with k[1]:

            metric(
                "PREDICTED VALUE",
                money(worklist["PredictedFutureSpend3M"].sum())
            )

        with k[2]:

            metric(
                "AVERAGE PRIORITY",
                number(worklist["OpportunityScore"].mean())
            )

        with k[3]:

            metric(
                "AT-RISK CUSTOMERS",
                number(
                    worklist["Segment"].str.contains("Risk").sum()
                )
            )

        st.subheader("Prioritised Retention Worklist")

        st.dataframe(
            worklist,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Export Retention Worklist",
            worklist.to_csv(index=False),
            "retention_worklist.csv",
            "text/csv"
        )

        actions = (
            worklist["RetentionAction"]
            .value_counts()
            .reset_index()
        )

        actions.columns = ["Action", "Customers"]

        fig = px.bar(
            actions,
            x="Customers",
            y="Action",
            orientation="h",
            title="Recommended Retention Actions"
        )

        st.plotly_chart(
            style_fig(fig),
            use_container_width=True
        )


# ==========================================
# REVENUE INTELLIGENCE
# ==========================================

elif page == "Revenue Intelligence":

    st.header("Revenue Intelligence")

    if scored.empty:

        st.warning("Predictions unavailable.")

    else:

        ranked = scored.sort_values(
            "PredictedFutureSpend3M",
            ascending=False
        )

        total = ranked[
            "PredictedFutureSpend3M"
        ].sum()

        st.subheader("Top Revenue Generating Customers")

        top_n = st.slider(
            "Number of customers",
            5,
            max(5, min(50, len(ranked))),
            min(15, max(5, len(ranked)))
        )

        fig = px.bar(
            ranked.head(top_n),
            x="CustomerID",
            y="PredictedFutureSpend3M",
            color="Segment",
            title="Highest Predicted Customer Value"
        )

        fig.update_xaxes(type="category")

        st.plotly_chart(
            style_fig(fig, 420),
            use_container_width=True
        )

        st.subheader("Revenue Concentration")

        if total > 0:

            curve = pd.DataFrame({

                "Customer Share": (
                    np.arange(1, len(ranked) + 1)
                    / len(ranked) * 100
                ),

                "Spend Share": (
                    ranked["PredictedFutureSpend3M"]
                    .clip(lower=0)
                    .cumsum()
                    / total * 100
                )

            })

            fig = px.line(
                curve,
                x="Customer Share",
                y="Spend Share",
                title="Cumulative Predicted Spend"
            )

            fig.add_shape(
                type="line",
                x0=0,
                y0=0,
                x1=100,
                y1=100,
                line=dict(dash="dash")
            )

            st.plotly_chart(
                style_fig(fig),
                use_container_width=True
            )

        st.subheader("Revenue Scenario Explorer")

        change = st.slider(
            "Assumed spend change (%)",
            -50,
            50,
            0
        )

        metric(
            "SCENARIO REVENUE",
            money(total * (1 + change / 100)),
            "Illustrative scenario, not a new ML prediction"
        )


# ==========================================
# DATA & MODEL
# ==========================================

elif page == "Data & Model":

    st.header("Data & Model Centre")

    k = st.columns(4)

    with k[0]:

        metric(
            "CUSTOMER RECORDS",
            number(len(features))
        )

    with k[1]:

        metric(
            "MODEL STATUS",
            "Loaded" if bundle else "Unavailable"
        )

    with k[2]:

        metric(
            "MODEL FEATURES",
            number(len(bundle["columns"]) if bundle else 0)
        )

    with k[3]:

        metric(
            "SCORED CUSTOMERS",
            number(len(scored))
        )

    if bundle:

        st.subheader("Model Configuration")

        st.write("Model:", bundle["name"])

        st.write("Target:", bundle["target"])

        st.write("Features:", bundle["columns"])

        model = bundle["model"]

        estimator = model

        if hasattr(model, "named_steps"):

            estimator = list(
                model.named_steps.values()
            )[-1]

        importance = getattr(
            estimator,
            "feature_importances_",
            None
        )

        if importance is not None:

            names = bundle["columns"]

            if len(names) == len(importance):

                imp = pd.DataFrame({

                    "Feature": names,

                    "Importance": importance

                }).nlargest(
                    15,
                    "Importance"
                ).sort_values("Importance")

                fig = px.bar(
                    imp,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Global Model Feature Importance"
                )

                st.plotly_chart(
                    style_fig(fig, 430),
                    use_container_width=True
                )

        else:

            st.info(
                "Feature importance is unavailable for this estimator."
            )

    else:

        st.error(
            "Trained model could not be loaded. Check the model file."
        )

    st.subheader("Dataset Quality")

    if not features.empty:

        quality = pd.DataFrame({

            "Column": features.columns,

            "Missing Values": [
                features[c].isna().sum()
                for c in features.columns
            ],

            "Missing Percentage": [
                features[c].isna().mean() * 100
                for c in features.columns
            ],

            "Data Type": [
                str(features[c].dtype)
                for c in features.columns
            ]

        })

        st.dataframe(
            quality,
            use_container_width=True,
            hide_index=True
        )

        with st.expander("Dataset Preview"):

            st.dataframe(
                features.head(100),
                use_container_width=True
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "CLV Intelligence | Customer Analytics | "
    "Machine Learning | RFM | Retention Intelligence"
)