from pathlib import Path
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="CLV Intelligence", layout="wide")
ROOT = Path(__file__).resolve().parents[1]

# ---------- Sidebar and theme ----------
page = st.sidebar.radio("Navigate", ["Overview", "Customer", "RFM", "Retention",
                                     "Revenue", "Model", "Data", "AI Customer Prediction"])

st.sidebar.title("CLV Intelligence")
st.sidebar.caption("PS 130 · Team 7")
dark = st.sidebar.toggle("Dark mode", value=True)
bg, card, text, line = (("#0b0f19", "#131a2a", "#e6e9f2", "#26304a") if dark
                        else ("#f7f8fb", "#ffffff", "#111827", "#e5e7eb"))
st.markdown(f"""<style>
.stApp, header[data-testid="stHeader"] {{background:{bg}; color:{text};}}
section[data-testid="stSidebar"] {{background:{card}; border-right:1px solid {line};}}
h1,h2,h3,p,label,[data-testid="stMetricValue"] {{color:{text} !important;}}
[data-testid="stMetric"] {{background:{card}; border:1px solid {line};
  border-radius:12px; padding:16px;}}
div[data-baseweb="select"] > div, input {{background:{card} !important; color:{text} !important;}}
</style>""", unsafe_allow_html=True)

def show(fig):
    fig.update_layout(template="plotly_dark" if dark else "plotly_white",
                      paper_bgcolor=card, plot_bgcolor=card, font_color=text)
    st.plotly_chart(fig, use_container_width=True, theme=None)

def download(frame, name):
    st.download_button("Download CSV", frame.to_csv(index=False), name, "text/csv")

# ---------- Data ----------
api = st.sidebar.text_input("API URL", "http://127.0.0.1:8000").rstrip("/")
try:
    requests.get(f"{api}/health", timeout=3).raise_for_status()
    st.sidebar.success("API online")
except requests.RequestException:
    st.sidebar.error("API offline")

def find_records(obj):
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for value in obj.values():
            found = find_records(value)
            if found and isinstance(found[0], dict):
                return found
    return []

source = st.sidebar.radio("Data source", ["FastAPI", "CSV upload"])
df = pd.DataFrame()
if source == "FastAPI":
    try:
        with st.spinner("Loading customers..."):
            r = requests.get(f"{api}/api/customers", timeout=20)
            r.raise_for_status()
            df = pd.DataFrame(find_records(r.json()))
    except (requests.RequestException, ValueError) as e:
        st.warning(f"Could not load customers: {e}")
else:
    file = st.sidebar.file_uploader("Customer-level CSV", type="csv")
    if file:
        try:
            df = pd.read_csv(file)
        except Exception as e:
            st.error(f"Invalid CSV: {e}")

page = st.sidebar.radio("Navigate", ["Overview", "Customer", "RFM", "Retention",
                                     "Revenue", "Model", "Data"])
if df.empty:
    st.info("No data yet. Start the API, or upload a CSV with one row per customer.")
    st.stop()

# ---------- Column mapping ----------
def pick(label, guesses):
    options = ["(none)"] + list(df.columns)
    clean = {c.lower().replace("_", "").replace(" ", ""): c for c in df.columns}
    match = next((clean[g] for g in guesses if g in clean), "(none)")
    return st.selectbox(label, options, index=options.index(match))

with st.sidebar.expander("Column mapping (check this)"):
    cid = pick("Customer ID", ["customerid", "id"])
    rec = pick("Recency (days)", ["recency", "recencydays"])
    freq = pick("Frequency", ["frequency", "purchasefrequency"])
    mon = pick("Total spend", ["monetary", "totalspend", "totalrevenue"])
    pred = pick("Predicted 3-month spend", ["predictedfuturespend3m", "predictedfuturespend",
                                            "predictedspend", "predictedclv", "prediction"])
    seg = pick("Segment", ["segment", "customersegment"])

required = [cid, rec, freq, mon, pred]
if "(none)" in required or len(set(required)) < 5:
    st.warning("Map five different columns in the sidebar: ID, recency, frequency, spend, prediction.")
    st.write("Available columns:", list(df.columns))
    st.stop()

d = pd.DataFrame({"CustomerID": df[cid].astype(str)})
for name, col in [("Recency", rec), ("Frequency", freq), ("Spend", mon), ("Predicted3M", pred)]:
    d[name] = pd.to_numeric(df[col], errors="coerce")
d["Segment"] = df[seg].astype(str) if seg != "(none)" else "Unassigned"
d = d.dropna()
if d.empty:
    st.error("No valid numeric rows. Check the column mapping.")
    st.stop()

d["AvgOrderValue"] = d.Spend / d.Frequency.where(d.Frequency > 0)
d["OpportunityScore"] = (100 * (0.5 * d.Predicted3M.rank(pct=True)
                                + 0.3 * d.Recency.rank(pct=True)
                                + 0.2 * d.Frequency.rank(pct=True))).round(1)
total = d.Predicted3M.clip(lower=0).sum()
ranked = d.sort_values("Predicted3M", ascending=False)
top_n = max(1, round(len(d) * 0.1))
share = ranked.head(top_n).Predicted3M.clip(lower=0).sum() / total * 100 if total else 0

st.title(page)
st.caption(f"{len(d):,} valid customers loaded · Forecast horizon: 3 months")

# ---------- Pages ----------
if page == "Overview":
    a, b, c, e = st.columns(4)
    a.metric("Customers", f"{len(d):,}")
    b.metric("Predicted revenue (3M)", f"{total:,.0f}")
    c.metric("Average predicted value", f"{d.Predicted3M.mean():,.0f}")
    e.metric("Top 10% revenue share", f"{share:.1f}%")
    left, right = st.columns(2)
    with left:
        show(px.histogram(d, x="Predicted3M", title="Predicted spend distribution"))
    with right:
        show(px.pie(d, names="Segment", hole=0.6, title="Customer segments"))
    st.subheader("Insights")
    st.write(f"- The top {top_n} customers account for {share:.1f}% of predicted revenue.")
    st.write(f"- Median time since last purchase is {d.Recency.median():.0f} days.")
    st.write(f"- {(d.Frequency <= 1).mean() * 100:.1f}% of customers have one purchase or fewer.")

elif page == "Customer":
    query = st.text_input("Search Customer ID")
    ids = d[d.CustomerID.str.contains(query, case=False, regex=False)].CustomerID
    if ids.empty:
        st.warning("No matching customer.")
    else:
        row = d[d.CustomerID == st.selectbox("Customer", ids)].iloc[0]
        cols = st.columns(3)
        for i, key in enumerate(["Spend", "Frequency", "Recency", "AvgOrderValue",
                                 "Predicted3M", "OpportunityScore"]):
            cols[i % 3].metric(key, f"{row[key]:,.1f}")
        st.write(f"**Segment:** {row.Segment}")
        download(d[d.CustomerID == row.CustomerID], "customer_report.csv")

elif page == "RFM":
    show(px.scatter(d, x="Recency", y="Spend", color="Segment",
                    hover_data=["CustomerID", "Frequency"], title="Recency vs spend"))
    show(px.scatter_3d(d, x="Recency", y="Frequency", z="Spend", color="Segment"))
    st.dataframe(d.groupby("Segment")[["Recency", "Frequency", "Spend", "Predicted3M"]].mean().round(1))
    fig = px.scatter(d, x="Recency", y="Predicted3M", color="Segment",
                     title="Value quadrant (lines show medians)", hover_data=["CustomerID"])
    fig.add_vline(x=d.Recency.median(), line_dash="dash")
    fig.add_hline(y=d.Predicted3M.median(), line_dash="dash")
    show(fig)

elif page == "Retention":
    st.caption("Opportunity score = 50% predicted value rank + 30% inactivity rank + "
               "20% frequency rank. It is a priority rule, not a churn probability.")
    chosen = st.multiselect("Segments", sorted(d.Segment.unique()), sorted(d.Segment.unique()))
    budget = st.number_input("Retention budget", min_value=0, value=10000, step=1000)
    cost = st.number_input("Assumed cost per customer", min_value=1, value=200)
    plan = d[d.Segment.isin(chosen)].sort_values("OpportunityScore", ascending=False)
    target = plan.head(int(budget // cost))
    a, b = st.columns(2)
    a.metric("Customers covered", f"{len(target):,}")
    b.metric("Their predicted spend (3M)", f"{target.Predicted3M.sum():,.0f}")
    st.caption("This is the value covered, not a proven uplift from retention.")
    st.dataframe(target, use_container_width=True, hide_index=True)
    download(target, "retention_list.csv")

elif page == "Revenue":
    n = st.slider("Top customers to show", 5, 50, 15)
    show(px.bar(ranked.head(n), x="CustomerID", y="Predicted3M", color="Segment",
                title="Top customers").update_xaxes(type="category"))
    curve = pd.DataFrame({"Customers %": [(i + 1) / len(d) * 100 for i in range(len(d))],
        "Revenue %": ranked.Predicted3M.clip(lower=0).cumsum().values / (total or 1) * 100})
    show(px.line(curve, x="Customers %", y="Revenue %", title="Revenue concentration"))
    change = st.slider("What-if: change in predicted spend (%)", -50, 50, 0)
    st.metric("Scenario revenue (3M)", f"{total * (1 + change / 100):,.0f}", f"{change}%")
    st.caption("A simple arithmetic scenario, not a new model prediction.")

elif page == "Model":
    st.info("Target: FutureSpend3M. This does not meet a 180 to 360 day horizon.")
    path = ROOT / "models" / "future_spend_model.joblib"
    try:
        import joblib
        model = joblib.load(path)
        names = getattr(model, "feature_names_in_", None)
        values = getattr(model, "feature_importances_", None)
        if names is None or values is None:
            st.warning("This saved object does not expose feature importance directly.")
        else:
            imp = pd.DataFrame({"Feature": names, "Importance": values}).sort_values("Importance")
            show(px.bar(imp, x="Importance", y="Feature", orientation="h"))
    except Exception as e:
        st.warning(f"Could not load model: {e}")
    st.write("**Limitations:** short horizon; past behaviour may not repeat; "
             "predictions are estimates; retention priority is rule-based.")
    st.write("For MAE, RMSE and R², show the output of `src/train.py`.")

else:
    st.dataframe(df.head(100), use_container_width=True)
    st.subheader("Missing values")
    st.dataframe(df.isna().sum().rename("Missing"))
    st.subheader("Statistics")
    st.dataframe(df.describe())
    download(d, "customer_intelligence.csv")