from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


# ============================================================
# CLV INTELLIGENCE — CUSTOMER ANALYTICS WORKSPACE
# File: dashboard/app.py
# Run from project root:
#   streamlit run dashboard/app.py --server.port 8502
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "data" / "features" / "customer_features.csv"
RETENTION_PATH = ROOT / "data" / "processed" / "retention_priorities.csv"
MODEL_PATH = ROOT / "models" / "future_spend_model.joblib"
METRICS_PATH = ROOT / "models" / "model_comparison.csv"

DEFAULT_API = os.getenv("CLV_API_URL", "http://127.0.0.1:8000").rstrip("/")
SEGMENT_ORDER = ["Platinum", "Gold", "Silver", "At-Risk"]
SEGMENT_COLORS = {
    "Platinum": "#69DDB8",
    "Gold": "#72A7FF",
    "Silver": "#A99BFF",
    "At-Risk": "#F2B96B",
}
CHART_TEMPLATE = "plotly_dark"

st.set_page_config(
    page_title="CLV Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- DESIGN SYSTEM -------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
      --bg:#08111f; --panel:#101d30; --panel2:#14243a; --line:rgba(148,163,184,.15);
      --text:#edf4ff; --muted:#9aabc2; --cyan:#48d6e5; --blue:#79a2ff;
      --mint:#69ddb8; --amber:#f2b96b; --rose:#ff8297;
    }
    html,body,[class*="css"] {font-family:'DM Sans',sans-serif;}
    .stApp {
      background:radial-gradient(ellipse at 78% 0%,rgba(50,111,166,.15),transparent 34%),
      linear-gradient(135deg,#07101c 0%,#0a1424 58%,#0b1728 100%); color:var(--text);
    }
    [data-testid="stHeader"]{background:rgba(7,16,29,.82);}
    [data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1a2b,#0a1524);border-right:1px solid var(--line);}
    [data-testid="stSidebar"]>div{padding-top:1.2rem;}
    .block-container{max-width:1540px;padding-top:1.65rem;padding-bottom:3rem;}
    h1,h2,h3{font-family:'Manrope',sans-serif!important;color:#f3f7ff;letter-spacing:-.035em;}
    h1{font-size:clamp(2rem,3.4vw,3.15rem)!important;font-weight:800!important;}
    h2{font-size:1.65rem!important;font-weight:750!important;}
    h3{font-size:1.08rem!important;font-weight:700!important;}
    .brand{font-family:'Manrope',sans-serif;font-size:1.3rem;font-weight:800;letter-spacing:-.04em;color:#f4f8ff;}
    .brand-mark{display:inline-flex;width:34px;height:34px;align-items:center;justify-content:center;border-radius:11px;margin-right:8px;color:#06131e;background:linear-gradient(135deg,#51e0e9,#7c9cff);font-weight:900;}
    .muted{color:var(--muted);font-size:.88rem;}
    .eyebrow{color:var(--cyan);text-transform:uppercase;letter-spacing:.18em;font-size:.7rem;font-weight:800;margin-bottom:.65rem;}
    .hero{border:1px solid rgba(92,190,222,.25);background:linear-gradient(115deg,rgba(20,55,83,.96),rgba(19,39,67,.93) 60%,rgba(31,49,83,.88));border-radius:22px;padding:29px 33px;margin:4px 0 27px;box-shadow:0 18px 55px rgba(0,0,0,.13);}
    .hero h1{margin:0 0 .55rem;}
    .hero p{color:#bfd0e5;max-width:800px;margin:0;line-height:1.7;font-size:.98rem;}
    .metric{background:linear-gradient(145deg,rgba(21,39,62,.98),rgba(15,29,47,.98));border:1px solid var(--line);border-radius:16px;padding:18px 19px;min-height:116px;}
    .metric-label{color:var(--muted);font-size:.76rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;margin-bottom:11px;}
    .metric-value{color:#f2f7ff;font-family:'Manrope',sans-serif;font-size:1.82rem;font-weight:800;letter-spacing:-.045em;overflow-wrap:anywhere;}
    .metric-note{color:#8ea3bd;font-size:.74rem;margin-top:5px;}
    .surface{background:rgba(16,29,48,.75);border:1px solid var(--line);border-radius:17px;padding:19px 20px;height:100%;}
    .hero-mini{border:1px solid var(--line);background:rgba(17,32,52,.82);border-radius:14px;padding:15px 17px;}
    .tag{display:inline-block;border:1px solid rgba(72,214,229,.3);color:#7ee6ee;background:rgba(72,214,229,.08);border-radius:999px;padding:5px 10px;font-size:.7rem;font-weight:800;letter-spacing:.04em;}
    .section-note{color:var(--muted);font-size:.86rem;margin-top:-7px;margin-bottom:18px;}
    .stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid rgba(91,206,225,.28);background:linear-gradient(110deg,#35c8d8,#659cff);color:#061521;font-weight:800;min-height:42px;}
    .stButton>button:hover,.stDownloadButton>button:hover{border-color:#8beaf0;color:#061521;filter:brightness(1.07);}
    .stTextInput input,.stSelectbox div[data-baseweb="select"]>div,.stNumberInput input,.stFileUploader section{background:#101e31!important;border-color:rgba(148,163,184,.22)!important;color:#edf4ff!important;border-radius:10px!important;}
    [data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden;}
    hr{border-color:var(--line);}
    .footer{border-top:1px solid var(--line);margin-top:40px;padding-top:17px;color:#8295ad;font-size:.76rem;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;}
    .stAlert{border-radius:12px;}
    @media(max-width:760px){.block-container{padding:1rem .8rem 2rem}.hero{padding:21px 19px;border-radius:16px}.metric{min-height:100px;padding:14px}.metric-value{font-size:1.45rem}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------- HELPERS -------------------------
def api_get(path: str, base: str, timeout: int = 4) -> Any:
    try:
        response = requests.get(f"{base}{path}", timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        return {"_error": str(exc)}


def api_post(path: str, payload: dict, base: str, timeout: int = 25) -> Any:
    try:
        response = requests.post(f"{base}{path}", json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        return {"_error": str(exc)}


def money(value: Any) -> str:
    try:
        n = float(value)
        if not np.isfinite(n):
            return "—"
        if abs(n) >= 1_000_000:
            return f"₹{n/1_000_000:,.2f}M"
        if abs(n) >= 100_000:
            return f"₹{n/100_000:,.2f}L"
        return f"₹{n:,.0f}"
    except Exception:
        return "—"


def fmt_num(value: Any, decimals: int = 0) -> str:
    try:
        n = float(value)
        return f"{n:,.{decimals}f}" if np.isfinite(n) else "—"
    except Exception:
        return "—"


def first_col(df: pd.DataFrame, choices: list[str]) -> str | None:
    return next((c for c in choices if c in df.columns), None)


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def chart_style(fig, height: int = 350):
    fig.update_layout(
        template=CHART_TEMPLATE,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#dce8f7", size=12),
        margin=dict(l=10, r=12, t=42, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=False, zeroline=False, linecolor="rgba(148,163,184,.15)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,.12)", zeroline=False),
    )
    return fig


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


@st.cache_resource(show_spinner=False)
def load_model_bundle():
    if not MODEL_PATH.exists():
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


def build_local_scores(features: pd.DataFrame, bundle: Any) -> pd.DataFrame:
    """Create predictions locally when API is offline; never invent a score."""
    if features.empty or bundle is None:
        return pd.DataFrame()
    model = bundle.get("model") if isinstance(bundle, dict) else bundle
    columns = bundle.get("feature_columns", []) if isinstance(bundle, dict) else []
    if not columns:
        columns = list(getattr(model, "feature_names_in_", []))
    if not columns:
        return pd.DataFrame()
    missing = [c for c in columns if c not in features.columns]
    if missing:
        return pd.DataFrame()
    try:
        X = features[columns].apply(pd.to_numeric, errors="coerce")
        preds = np.maximum(0, model.predict(X))
        scored = features.copy()
        scored["PredictedFutureSpend3M"] = preds
        scored["PredictionHorizon"] = "3 months"
        return scored
    except Exception:
        return pd.DataFrame()


def assign_segments(df: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Value-based percentile segments; ties may create slightly uneven groups."""
    result = df.copy()
    values = pd.to_numeric(result[value_column], errors="coerce").fillna(0)
    if len(result) == 0:
        result["Segment"] = []
        return result
    ranks = values.rank(method="first", ascending=False, pct=True)
    result["Segment"] = np.select(
        [ranks <= .10, ranks <= .30, ranks <= .60],
        ["Platinum", "Gold", "Silver"],
        default="At-Risk",
    )
    actions = {
        "Platinum": "VIP loyalty rewards and exclusive offers",
        "Gold": "Personalised bundles and repeat-purchase incentives",
        "Silver": "Product discovery and engagement offers",
        "At-Risk": "Reactivation offer and win-back communication",
    }
    result["RetentionAction"] = result["Segment"].map(actions)
    # OpportunityScore is a prioritisation score, not churn probability.
    recency = pd.to_numeric(result.get("RecencyDays", 0), errors="coerce")
    if not isinstance(recency, pd.Series):
        recency = pd.Series(0, index=result.index)
    recency_score = (recency.fillna(recency.median() if recency.notna().any() else 0) / 180).clip(0, 1)
    value_rank = values.rank(pct=True).fillna(0)
    result["OpportunityScore"] = ((value_rank * .65 + recency_score * .35) * 100).round(1)
    return result


def normalise_retention(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    aliases = {
        "customer_id": "CustomerID",
        "PredictedCLV": "PredictedFutureSpend3M",
        "PredictedValue": "PredictedFutureSpend3M",
        "prediction": "PredictedFutureSpend3M",
        "segment": "Segment",
        "retention_action": "RetentionAction",
    }
    rename = {old: new for old, new in aliases.items() if old in df.columns and new not in df.columns}
    return df.rename(columns=rename)


def render_table(df: pd.DataFrame, max_rows: int = 500):
    if df.empty:
        st.info("No records are available for this section yet.")
    else:
        st.dataframe(df.head(max_rows), use_container_width=True, hide_index=True)


# ------------------------- SIDEBAR -------------------------
with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">✦</span>CLV Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="muted">CUSTOMER VALUE & RETENTION PLATFORM</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "CLV Predictions", "Customer 360", "RFM Analytics", "Retention Studio", "Data & Model"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**Backend connection**")
    api_url = st.text_input("API URL", value=DEFAULT_API, label_visibility="collapsed").strip().rstrip("/")
    health = api_get("/health", api_url)
    if "_error" in health:
        st.error("API offline · local mode")
        st.caption("Local model predictions can still work if the model and feature CSV exist.")
    else:
        st.success("API connected")
        st.caption("Live backend services available")
    st.markdown("---")
    st.caption("PROJECT  ·  CUSTOMER ANALYTICS")
    st.caption("Predictive modelling • Behavioural segmentation")


# ------------------------- LOAD DATA -------------------------
features_df = load_csv(FEATURES_PATH)
features_df = normalise_retention(features_df)
if "CustomerID" in features_df.columns:
    features_df["CustomerID"] = features_df["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True)

saved_retention = normalise_retention(load_csv(RETENTION_PATH))
if "CustomerID" in saved_retention.columns:
    saved_retention["CustomerID"] = saved_retention["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True)

bundle = load_model_bundle()
local_scored = build_local_scores(features_df, bundle)
model_info = api_get("/api/model", api_url)
overview_api = api_get("/api/overview", api_url)
retention_api = api_get("/api/retention", api_url)
segments_api = api_get("/api/segments", api_url)

# API retention data takes precedence; local model-scored data is the offline fallback.
api_retention_df = normalise_retention(pd.DataFrame(retention_api if isinstance(retention_api, list) else []))
if api_retention_df.empty:
    api_retention_df = saved_retention
if api_retention_df.empty:
    working_df = local_scored
else:
    working_df = api_retention_df.copy()

value_col = first_col(working_df, ["PredictedFutureSpend3M", "PredictedCLV", "PredictedValue", "Prediction"])
if not working_df.empty and value_col:
    working_df[value_col] = pd.to_numeric(working_df[value_col], errors="coerce")
    working_df = working_df.dropna(subset=[value_col]).copy()
    if "Segment" not in working_df.columns:
        working_df = assign_segments(working_df, value_col)
    elif "RetentionAction" not in working_df.columns:
        working_df = assign_segments(working_df, value_col)

# If only stored predictions exist, use them; if no scored file but model works, local_scored is the real model output.
if value_col is None and not local_scored.empty:
    working_df = assign_segments(local_scored, "PredictedFutureSpend3M")
    value_col = "PredictedFutureSpend3M"

customer_count = len(features_df)
scored_count = len(working_df)
segment_col = first_col(working_df, ["Segment", "segment"])
customer_id_col = first_col(working_df, ["CustomerID", "customer_id"])

# ------------------------- HERO -------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Predictive customer intelligence</div>
      <h1>Understand customers. Predict value. Act with confidence.</h1>
      <p>One workspace for future-spend prediction, customer behaviour, value segmentation and
      retention prioritisation — powered by your trained machine-learning model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "_error" in health:
    st.info("Running in local-data mode. The website can display your dataset and make local model predictions; API-dependent functions will use the local model where possible.")

# ------------------------- OVERVIEW -------------------------
if page == "Overview":
    st.markdown("## Executive overview")
    st.markdown('<div class="section-note">A live snapshot of the customer dataset, scored value and segment coverage.</div>', unsafe_allow_html=True)

    total_value = working_df[value_col].sum() if value_col and not working_df.empty else None
    avg_value = working_df[value_col].mean() if value_col and not working_df.empty else None
    repeat_rate = None
    if "PurchaseFrequency" in features_df.columns and not features_df.empty:
        freq = pd.to_numeric(features_df["PurchaseFrequency"], errors="coerce").fillna(0)
        repeat_rate = float(freq.gt(1).mean() * 100)

    k = st.columns(4)
    with k[0]: metric_card("CUSTOMER PROFILES", fmt_num(customer_count), "Engineered customer records")
    with k[1]: metric_card("SCORED CUSTOMERS", fmt_num(scored_count), "Available model predictions")
    with k[2]: metric_card("TOTAL PREDICTED VALUE", money(total_value) if total_value is not None else "—", "Sum of scored future spend")
    with k[3]: metric_card("REPEAT CUSTOMER RATE", f"{repeat_rate:.1f}%" if repeat_rate is not None else "—", "Purchase frequency greater than one")

    st.markdown("### Customer value landscape")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="surface">', unsafe_allow_html=True)
        st.markdown("#### Future-spend distribution")
        if value_col and not working_df.empty:
            fig = px.histogram(working_df, x=value_col, nbins=30,
                               color_discrete_sequence=["#48d6e5"],
                               labels={value_col: "Predicted future spend"})
            fig.update_traces(marker_line_width=0)
            st.plotly_chart(chart_style(fig, 330), use_container_width=True)
        else:
            st.warning("No predictions are available. Check that the model file and feature dataset exist.")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="surface">', unsafe_allow_html=True)
        st.markdown("#### Customer segment mix")
        if segment_col and not working_df.empty:
            counts = working_df[segment_col].value_counts().rename_axis("Segment").reset_index(name="Customers")
            fig = px.pie(counts, names="Segment", values="Customers", hole=.68,
                         color="Segment", color_discrete_map=SEGMENT_COLORS)
            fig.update_traces(textposition="inside", textinfo="percent")
            st.plotly_chart(chart_style(fig, 330), use_container_width=True)
        else:
            st.info("Segment distribution appears after customer predictions are available.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Customer value leaders")
    if not working_df.empty and value_col:
        display = [c for c in ["CustomerID", value_col, "Segment", "RetentionAction", "RecencyDays", "PurchaseFrequency"] if c in working_df.columns]
        top = working_df.sort_values(value_col, ascending=False).head(10)[display]
        render_table(top)
    else:
        st.info("No scored customers yet. Open CLV Predictions to generate a prediction.")

# ------------------------- PREDICTIONS -------------------------
elif page == "CLV Predictions":
    st.markdown("## CLV prediction workspace")
    st.markdown('<div class="section-note">Score one customer or a batch of customer IDs using the trained regression model.</div>', unsafe_allow_html=True)

    model_name = "Trained regression model"
    horizon = "3 months"
    target = "FutureSpend3M"
    features_used = []
    if isinstance(model_info, dict) and "_error" not in model_info:
        model_name = model_info.get("model_name", model_name)
        horizon = f"{model_info.get('horizon_months', 3)} months"
        target = model_info.get("target", target)
        features_used = model_info.get("features", [])
    elif isinstance(bundle, dict):
        model_name = bundle.get("model_name", type(bundle.get("model")).__name__ if bundle.get("model") is not None else model_name)
        target = bundle.get("target", target)
        horizon = bundle.get("prediction_horizon", horizon)

    m = st.columns(3)
    with m[0]: metric_card("ACTIVE MODEL", str(model_name), "Loaded model artifact")
    with m[1]: metric_card("FORECAST HORIZON", horizon, "Current trained target")
    with m[2]: metric_card("INPUT FEATURES", fmt_num(len(features_used or (bundle.get("feature_columns", []) if isinstance(bundle, dict) else []))), "Model input variables")
    st.caption(f"Target: `{target}`. The existing model predicts three-month future spend; this dashboard does not label it as a validated 6–12 month CLV forecast.")

    st.markdown("### Individual prediction")
    c1, c2 = st.columns([2, 1])
    with c1:
        customer_id = st.text_input("Customer ID", placeholder="For example: 18102")
    with c2:
        st.write("")
        run_one = st.button("Generate prediction", use_container_width=True)

    if run_one:
        cid = customer_id.strip().removesuffix(".0")
        if not cid:
            st.error("Enter a customer ID.")
        else:
            # Prefer API; fall back to the exact local trained model if backend is offline.
            result = api_post("/predict", {"customer_id": cid}, api_url)
            if "_error" in result:
                if not local_scored.empty and "CustomerID" in local_scored.columns:
                    match = local_scored[local_scored["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True) == cid]
                    if not match.empty:
                        row = match.iloc[0]
                        result = row.to_dict()
                        result["PredictedFutureSpend3M"] = float(row["PredictedFutureSpend3M"])
                        result["PredictionHorizon"] = "3 months"
                        result["Segment"] = assign_segments(local_scored, "PredictedFutureSpend3M").set_index("CustomerID").loc[cid, "Segment"] if "CustomerID" in local_scored.columns else "Not assigned"
                    else:
                        result = {"_error": f"Customer {cid} was not found in the feature dataset."}
            if "_error" not in result:
                pred = result.get("PredictedFutureSpend3M", result.get("PredictedCLV", result.get("prediction")))
                st.success("Prediction generated.")
                p = st.columns(3)
                with p[0]: metric_card("PREDICTED FUTURE SPEND", money(pred), result.get("PredictionHorizon", horizon))
                with p[1]: metric_card("VALUE SEGMENT", str(result.get("Segment", "Not assigned")), "Percentile-based value tier")
                with p[2]: metric_card("RECENCY", f"{fmt_num(result.get('RecencyDays'))} days", "Since last purchase")
                with st.expander("Prediction details", expanded=True):
                    st.json(result)
            else:
                st.error(f"Prediction failed: {result['_error']}")

    st.markdown("---")
    st.markdown("### Batch scoring")
    st.write("Upload a CSV with a `CustomerID` column. Up to 1,000 customer IDs can be scored in one request.")
    upload = st.file_uploader("Upload customer ID list", type=["csv"], key="batch_ids")
    if upload:
        try:
            upload_df = pd.read_csv(upload)
            st.dataframe(upload_df.head(8), use_container_width=True, hide_index=True)
            if "CustomerID" not in upload_df.columns:
                st.error("CSV must contain a column named `CustomerID`.")
            elif st.button("Score uploaded customers", type="primary"):
                ids = upload_df["CustomerID"].dropna().astype(str).str.replace(r"\.0$", "", regex=True).unique().tolist()[:1000]
                result = api_post("/batch_score", {"customer_ids": ids}, api_url, timeout=60)
                if "_error" in result:
                    if not local_scored.empty and "CustomerID" in local_scored.columns:
                        scored = local_scored[local_scored["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True).isin(ids)].copy()
                        if not scored.empty:
                            scored = assign_segments(scored, "PredictedFutureSpend3M")
                            result = {"customers": scored.to_dict(orient="records"), "requested": len(ids), "matched": len(scored)}
                        else:
                            result = {"_error": "No uploaded customer IDs matched the local feature dataset."}
                if "_error" not in result:
                    scored = pd.DataFrame(result.get("customers", []))
                    st.success(f"Scored {result.get('matched', len(scored))} of {result.get('requested', len(ids))} requested customers.")
                    render_table(scored)
                    if not scored.empty:
                        st.download_button("Download scored results", scored.to_csv(index=False), "clv_batch_scores.csv", "text/csv")
                else:
                    st.error(result["_error"])
        except Exception as exc:
            st.error(f"Could not process CSV: {exc}")

# ------------------------- CUSTOMER 360 -------------------------
elif page == "Customer 360":
    st.markdown("## Customer 360")
    st.markdown('<div class="section-note">A unified profile of customer purchase behaviour, predicted value and retention context.</div>', unsafe_allow_html=True)
    cid = st.text_input("Find customer by ID", placeholder="e.g. 18102")
    if st.button("Open customer profile", type="primary") and cid.strip():
        clean_id = cid.strip().removesuffix(".0")
        row = pd.DataFrame()
        if not local_scored.empty and "CustomerID" in local_scored.columns:
            row = local_scored[local_scored["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True) == clean_id]
        if row.empty and not features_df.empty and "CustomerID" in features_df.columns:
            row = features_df[features_df["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True) == clean_id]
        if row.empty:
            api_result = api_post("/predict", {"customer_id": clean_id}, api_url)
            if "_error" not in api_result:
                row = pd.DataFrame([api_result])
        if row.empty:
            st.error("Customer ID not found in the available customer dataset.")
        else:
            r = row.iloc[0]
            cols = st.columns(4)
            with cols[0]: metric_card("PREDICTED SPEND", money(r.get("PredictedFutureSpend3M")), "Three-month forecast")
            with cols[1]: metric_card("HISTORICAL SPEND", money(r.get("TotalSpend")), "Observed spend")
            with cols[2]: metric_card("PURCHASE FREQUENCY", fmt_num(r.get("PurchaseFrequency")), "Purchase events")
            with cols[3]: metric_card("RECENCY", f"{fmt_num(r.get('RecencyDays'))} days", "Since last purchase")
            st.markdown("### Customer profile")
            st.json(r.to_dict())
            st.markdown("### Behaviour snapshot")
            fields = [("PurchaseFrequency", "Purchase frequency"), ("TotalSpend", "Total spend"), ("TotalItems", "Items purchased"), ("UniqueProducts", "Unique products"), ("AverageOrderValue", "Average order value"), ("RecencyDays", "Recency")]
            present = [(key, label, r.get(key)) for key, label in fields if key in row.columns]
            if present:
                chart_df = pd.DataFrame([{"Metric": label, "Value": float(value) if pd.notna(value) else 0} for key, label, value in present])
                fig = px.bar(chart_df, x="Metric", y="Value", color="Metric",
                             color_discrete_sequence=["#48d6e5", "#79a2ff", "#69ddb8", "#f2b96b", "#a99bff", "#ff8297"])
                fig.update_layout(showlegend=False)
                st.plotly_chart(chart_style(fig, 330), use_container_width=True)

# ------------------------- RFM ANALYTICS -------------------------
elif page == "RFM Analytics":
    st.markdown("## RFM analytics")
    st.markdown('<div class="section-note">Explore recency, frequency and monetary behaviour across your engineered customer base.</div>', unsafe_allow_html=True)
    rfm = features_df.copy()
    needed = ["RecencyDays", "PurchaseFrequency", "TotalSpend"]
    if rfm.empty or not all(c in rfm.columns for c in needed):
        st.warning("RFM features are missing. Check `data/features/customer_features.csv`.")
    else:
        for col in needed:
            rfm[col] = pd.to_numeric(rfm[col], errors="coerce")
        m = st.columns(3)
        with m[0]: metric_card("AVG. RECENCY", f"{rfm['RecencyDays'].mean():,.1f} days", "Lower generally means more recent")
        with m[1]: metric_card("AVG. FREQUENCY", fmt_num(rfm["PurchaseFrequency"].mean(), 1), "Average purchase events")
        with m[2]: metric_card("TOTAL HISTORICAL SPEND", money(rfm["TotalSpend"].sum()), "Across customer feature records")
        left, right = st.columns(2)
        with left:
            fig = px.scatter(rfm, x="RecencyDays", y="PurchaseFrequency",
                             size="TotalSpend", color="TotalSpend",
                             color_continuous_scale=["#284c70", "#48d6e5", "#9a9cff"],
                             hover_data=[c for c in ["CustomerID", "TotalSpend", "UniqueProducts"] if c in rfm.columns],
                             labels={"RecencyDays": "Recency (days)", "PurchaseFrequency": "Purchase frequency"})
            st.plotly_chart(chart_style(fig, 390), use_container_width=True)
        with right:
            fig = px.histogram(rfm, x="TotalSpend", nbins=32,
                               color_discrete_sequence=["#79a2ff"],
                               labels={"TotalSpend": "Historical monetary value"})
            st.plotly_chart(chart_style(fig, 390), use_container_width=True)
        st.markdown("### Customer RFM table")
        sort_by = st.selectbox("Sort customer records by", needed, index=0)
        render_table(rfm.sort_values(sort_by, ascending=(sort_by == "RecencyDays")), 100)

# ------------------------- RETENTION STUDIO -------------------------
elif page == "Retention Studio":
    st.markdown("## Retention studio")
    st.markdown('<div class="section-note">Turn customer value segments into a prioritised, exportable retention worklist.</div>', unsafe_allow_html=True)
    if working_df.empty:
        st.warning("No scored customers available. Train/load the model and ensure the feature CSV is present.")
    else:
        if segment_col is None:
            working_df = assign_segments(working_df, value_col)
            segment_col = "Segment"
        options = [s for s in SEGMENT_ORDER if s in working_df[segment_col].astype(str).unique()]
        chosen = st.multiselect("Filter segments", options, default=options)
        filtered = working_df[working_df[segment_col].astype(str).isin(chosen)].copy()
        k = st.columns(3)
        with k[0]: metric_card("CUSTOMERS IN WORKLIST", fmt_num(len(filtered)), "Current segment filter")
        with k[1]: metric_card("PREDICTED VALUE", money(filtered[value_col].sum()) if value_col else "—", "Combined future spend")
        avg_op = pd.to_numeric(filtered["OpportunityScore"], errors="coerce").mean() if "OpportunityScore" in filtered.columns and not filtered.empty else None
        with k[2]: metric_card("AVG. OPPORTUNITY SCORE", f"{avg_op:.1f}/100" if pd.notna(avg_op) else "—", "Prioritisation score, not churn probability")
        show = [c for c in ["CustomerID", value_col, "Segment", "OpportunityScore", "RetentionAction", "RecencyDays", "PurchaseFrequency", "TotalSpend"] if c and c in filtered.columns]
        if value_col and not filtered.empty:
            filtered = filtered.sort_values(value_col, ascending=False)
        st.markdown("### Prioritised customer list")
        render_table(filtered[show] if show else filtered, 1000)
        st.download_button("Export retention worklist", filtered.to_csv(index=False), "retention_priority_list.csv", "text/csv")
        if "RetentionAction" in filtered.columns:
            action_counts = filtered["RetentionAction"].fillna("Not assigned").value_counts().rename_axis("Recommended action").reset_index(name="Customers")
            fig = px.bar(action_counts, x="Customers", y="Recommended action", orientation="h",
                         color="Customers", color_continuous_scale=["#244b68", "#48d6e5"])
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(chart_style(fig, 340), use_container_width=True)
        st.caption("Segments are based on predicted-value percentiles. Retention actions are recommendations; this is not a trained churn-probability model.")

# ------------------------- DATA & MODEL -------------------------
elif page == "Data & Model":
    st.markdown("## Data & model centre")
    st.markdown('<div class="section-note">Inspect model availability, feature coverage and evaluation artefacts.</div>', unsafe_allow_html=True)
    model_bundle_name = bundle.get("model_name", "Saved estimator") if isinstance(bundle, dict) else (type(bundle).__name__ if bundle is not None else "Unavailable")
    cols = st.columns(4)
    with cols[0]: metric_card("FEATURE RECORDS", fmt_num(len(features_df)), "customer_features.csv")
    with cols[1]: metric_card("FEATURE COUNT", fmt_num(len(bundle.get("feature_columns", [])) if isinstance(bundle, dict) else 0), "Inputs stored in model bundle")
    with cols[2]: metric_card("MODEL STATUS", "Loaded" if bundle is not None else "Missing", "future_spend_model.joblib")
    with cols[3]: metric_card("SCORED RECORDS", fmt_num(len(working_df)), "Available predictions")
    st.markdown("### Model configuration")
    st.write(f"**Estimator:** {model_bundle_name}")
    if isinstance(bundle, dict):
        st.json({
            "model_name": bundle.get("model_name", model_bundle_name),
            "target": bundle.get("target", "Unknown"),
            "prediction_horizon": bundle.get("prediction_horizon", "Not specified"),
            "feature_columns": bundle.get("feature_columns", []),
        })
    elif bundle is None:
        st.error("Model file not found or could not be loaded. Run `python src/train.py` after confirming dependencies and feature data.")
    else:
        st.caption("Model artifact loaded. Metadata bundle is not available.")
    st.markdown("### Model comparison")
    metrics = load_csv(METRICS_PATH)
    if not metrics.empty:
        render_table(metrics)
        if {"Model", "RMSE"}.issubset(metrics.columns):
            fig = px.bar(metrics, x="Model", y="RMSE", color="Model",
                         color_discrete_sequence=["#48d6e5", "#79a2ff"],
                         title="RMSE comparison · lower is better")
            st.plotly_chart(chart_style(fig, 330), use_container_width=True)
    else:
        st.info("No model_comparison.csv found. Train both Random Forest and XGBoost to generate the comparison.")
    st.markdown("### Feature dataset preview")
    render_table(features_df.head(30))

# ------------------------- FOOTER -------------------------
st.markdown(
    '<div class="footer"><span>✦ CLV Intelligence · Predictive customer analytics</span>'
    '<span>Model outputs reflect the currently trained prediction horizon.</span></div>',
    unsafe_allow_html=True,
)
