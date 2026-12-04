import pandas as pd
import plotly.express as px
import requests
import streamlit as st

def norm(name):
    return str(name).lower().replace("_", "").replace(" ", "")

def clean_id(series):
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

def guess(columns, *names):
    lookup = {norm(c): c for c in columns}
    return next((lookup[n] for n in names if n in lookup), None)

def select(label, columns, default, key):
    options = ["(none)"] + list(columns)
    choice = st.selectbox(label, options, key=key,
                          index=options.index(default) if default in options else 0)
    return None if choice == "(none)" else choice

def render(d, api, root, show, download, find_records):
    st.markdown("<style>.stButton button, .stDownloadButton button {background:#6366f1;"
                "color:white;border:0;border-radius:10px}</style>", unsafe_allow_html=True)

    # Historical features
    files = sorted((root / "data" / "features").glob("*.csv"))
    if not files:
        st.error("No CSV found in data/features.")
        return
    path = st.selectbox("Feature dataset", files, format_func=lambda p: p.name)
    feats = pd.read_csv(path)
    id_col = select("Customer ID column", feats.columns,
                    guess(feats.columns, "customerid", "id"), "ai_id")
    if not id_col:
        return
    ids = clean_id(feats[id_col])
    query = st.text_input("Search Customer ID", key="ai_search").strip()
    matches = ids[ids.str.contains(query, case=False, regex=False)].unique()
    if len(matches) == 0:
        st.warning("No matching customer.")
        return
    customer = st.selectbox("Customer", matches, key="ai_customer")
    rows = feats[ids == customer]
    if len(rows) > 1:
        st.error("This file has several rows per customer. Choose a customer-level file.")
        return
    row = rows.iloc[0]

    # Customer 360
    st.subheader("Customer 360")
    wanted = {"Total spend": ("monetary", "totalspend", "totalrevenue"),
              "Frequency": ("frequency", "purchasefrequency"),
              "Recency (days)": ("recency", "recencydays"),
              "Avg order value": ("avgordervalue", "averageordervalue", "aov"),
              "Unique products": ("uniqueproducts", "numuniqueproducts", "productdiversity")}
    profile = {}
    for box, (label, names) in zip(st.columns(5), wanted.items()):
        col = guess(feats.columns, *names)
        profile[label] = row[col] if col else None
        box.metric(label, "n/a" if col is None or pd.isna(row[col]) else f"{row[col]:,.1f}")

    # Actual request schema
    try:
        spec = requests.get(f"{api}/openapi.json", timeout=10).json()
        schema = spec["paths"]["/predict"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        if "$ref" in schema:
            schema = spec["components"]["schemas"][schema["$ref"].split("/")[-1]]
        fields = schema["properties"]
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Could not read the /predict schema ({e}). Send me backend/main.py.")
        return

    payload, missing = {}, []
    with st.expander("Request mapping (verify before predicting)"):
        for field in fields:
            col = select(field, feats.columns, guess(feats.columns, norm(field)), f"map_{field}")
            if col is None or pd.isna(row[col]):
                if field in schema.get("required", []):
                    missing.append(field)
                continue
            value = row[col]
            payload[field] = value.item() if hasattr(value, "item") else value
        st.json(payload)
    if missing:
        st.warning(f"Map these required fields first: {', '.join(missing)}")

    # Prediction
    signature = (customer, path.name, str(payload), api)
    if st.button("Generate Prediction", type="primary", disabled=bool(missing) or not payload):
        st.session_state.pop("ai_result", None)
        try:
            with st.spinner("Running model..."):
                r = requests.post(f"{api}/predict", json=payload, timeout=20)
            if r.ok:
                st.session_state.ai_result = (signature, r.json())
            else:
                st.error(f"API error {r.status_code}: {r.text}")
        except (requests.RequestException, ValueError) as e:
            st.error(f"Prediction failed: {e}")

    prediction = None
    saved = st.session_state.get("ai_result")
    if saved and saved[0] == signature and isinstance(saved[1], dict):
        numbers = {k: v for k, v in saved[1].items()
                   if isinstance(v, (int, float)) and norm(k) != "customerid"}
        default = next((k for k in numbers if "predict" in norm(k) or "spend" in norm(k)), None)
        key = select("Response field holding the prediction", numbers, default, "ai_response")
        if key:
            prediction = numbers[key]
            st.metric("Predicted spend, next 3 months", f"{prediction:,.2f}")

    # Segment, score, retention action
    score_row = d[clean_id(d.CustomerID) == customer]
    score = score_row.OpportunityScore.iloc[0] if len(score_row) else None
    segment = score_row.Segment.iloc[0] if len(score_row) else None
    action = None
    try:
        response = requests.get(f"{api}/api/retention", timeout=15)
        response.raise_for_status()
        for rec in find_records(response.json()):
            lookup = {norm(k): v for k, v in rec.items()}
            rid = lookup.get("customerid")
            if rid is not None and clean_id(pd.Series([rid])).iloc[0] == customer:
                action = next((v for k, v in lookup.items()
                               if "action" in k or "recommend" in k), None)
                segment = next((v for k, v in lookup.items() if "segment" in k), segment)
                break
    except (requests.RequestException, ValueError, AttributeError):
        st.warning("Retention endpoint could not be read.")
    a, b = st.columns(2)
    a.metric("Segment", segment or "n/a")
    b.metric("Retention opportunity score", "n/a" if score is None else f"{score:.1f}")
    st.caption("The score is a priority rule, not a churn probability.")
    st.info(f"Recommended action: {action}" if action else
            "No action returned for this customer by /api/retention.")

    # Model explanation
    st.subheader("What the model relies on")
    try:
        import joblib
        model = joblib.load(root / "models" / "future_spend_model.joblib")
        imp = pd.DataFrame({"Feature": model.feature_names_in_,
                            "Importance": model.feature_importances_})
        show(px.bar(imp.nlargest(10, "Importance").sort_values("Importance"),
                    x="Importance", y="Feature", orientation="h"))
        st.caption("Global importance across all training data. It does not explain "
                   "why this particular customer received this value.")
    except Exception as e:
        st.warning(f"Feature importance unavailable: {e}")

    # Historical behaviour
    st.subheader("Purchase history")
    history = sorted((root / "data" / "processed").glob("*.csv"))
    if history:
        source = st.selectbox("Transaction file", history, format_func=lambda p: p.name)
        tx = pd.read_csv(source)
        c1, c2, c3 = st.columns(3)
        with c1:
            tid = select("ID", tx.columns, guess(tx.columns, "customerid"), "tx_id")
        with c2:
            date = select("Date", tx.columns, guess(tx.columns, "invoicedate", "date",
                                                    "orderdate", "transactiondate"), "tx_date")
        with c3:
            amount = select("Line amount", tx.columns,
                            guess(tx.columns, "totalprice", "totalamount", "amount",
                                  "revenue", "sales"), "tx_amount")
        if tid and date and amount:
            mine = tx[clean_id(tx[tid]) == customer]
            series = pd.DataFrame({
                "Date": pd.to_datetime(mine[date], errors="coerce"),
                "Spend": pd.to_numeric(mine[amount], errors="coerce")}).dropna()
            if series.empty:
                st.info("No dated transactions for this customer.")
            else:
                monthly = series.groupby(series.Date.dt.to_period("M")).Spend.sum()
                show(px.bar(x=monthly.index.astype(str), y=monthly.values,
                            labels={"x": "Month", "y": "Net spend"}).update_xaxes(type="category"))
    else:
        st.info("No CSV found in data/processed.")

    # Report
    if prediction is None:
        st.caption("Generate a prediction to enable the report download.")
    else:
        report = {"CustomerID": customer, **profile, "PredictedSpend": prediction,
                  "HorizonMonths": 3, "Segment": segment,
                  "OpportunityScore": score, "RecommendedAction": action}
        download(pd.DataFrame([report]), f"customer_{customer}_report.csv")
elif page == "AI Customer Prediction":
    import aipage
    aipage.render(d, api, ROOT, show, download, find_records)