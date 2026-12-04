from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

RETENTION_FILE = ROOT / "data" / "processed" / "retention_priorities.csv"
FEATURES_FILE = ROOT / "data" / "features" / "customer_features.csv"
MODEL_FILE = ROOT / "models" / "future_spend_model.joblib"

st.set_page_config(
    page_title="CLV Intelligence | Project 130",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM STYLING
# =========================================================

st.markdown("""
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    .main-title {
        font-size: 2.15rem;
        font-weight: 750;
        letter-spacing: -1px;
    }

    .subtitle {
        opacity: 0.70;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.22);
        padding: 16px;
        border-radius: 12px;
    }

    .section-label {
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        opacity: 0.65;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. DATA LOADING
# =========================================================

@st.cache_data
def load_data():

    if not RETENTION_FILE.exists():
        raise FileNotFoundError(
            f"Retention file not found: {RETENTION_FILE}"
        )

    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURES_FILE}"
        )

    retention = pd.read_csv(RETENTION_FILE)
    features = pd.read_csv(FEATURES_FILE)

    required_retention = {
        "CustomerID",
        "PredictedCLV",
        "Segment"
    }

    required_features = {
        "CustomerID",
        "PurchaseFrequency",
        "TotalSpend",
        "RecencyDays"
    }

    if not required_retention.issubset(retention.columns):
        raise ValueError(
            "Retention CSV is missing required columns: "
            + str(required_retention - set(retention.columns))
        )

    if not required_features.issubset(features.columns):
        raise ValueError(
            "Feature CSV is missing required columns: "
            + str(required_features - set(features.columns))
        )

    retention["CustomerID"] = pd.to_numeric(
        retention["CustomerID"], errors="coerce"
    )

    features["CustomerID"] = pd.to_numeric(
        features["CustomerID"], errors="coerce"
    )

    retention["PredictedCLV"] = pd.to_numeric(
        retention["PredictedCLV"], errors="coerce"
    )

    data = retention.merge(
        features.drop_duplicates("CustomerID"),
        on="CustomerID",
        how="left",
        suffixes=("", "_feature")
    )

    data = data.dropna(
        subset=["CustomerID", "PredictedCLV", "Segment"]
    )

    data = data.drop_duplicates("CustomerID")

    numeric_columns = data.select_dtypes(
        include="number"
    ).columns

    data[numeric_columns] = data[numeric_columns].replace(
        [float("inf"), float("-inf")], pd.NA
    )

    return data


try:
    df = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.info(
        "Run the preprocessing, feature engineering and retention "
        "scripts before starting the dashboard."
    )
    st.stop()


# =========================================================
# 4. HELPERS
# =========================================================

SEGMENT_ORDER = [
    "Platinum",
    "Gold",
    "Silver",
    "At-Risk / Low Yield"
]


def money(value):
    return f"₹{value:,.2f}"


def number(value):
    return f"{value:,.0f}"


def section(title, description=None):

    st.markdown(f"### {title}")

    if description:
        st.caption(description)


def safe_average(column):

    if column not in df.columns:
        return 0

    return float(df[column].mean())


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("## CLV Intelligence")

    st.caption("PROJECT 130 · CUSTOMER ANALYTICS")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "CLV Analytics",
            "RFM Analysis",
            "Segments & Retention",
            "Customer Explorer",
            "Data & Model"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### Global filters")

    selected_segments = st.multiselect(
        "Customer segments",
        options=SEGMENT_ORDER,
        default=SEGMENT_ORDER
    )

    min_clv = float(df["PredictedCLV"].min())
    max_clv = float(df["PredictedCLV"].max())

    if min_clv == max_clv:
        clv_range = (min_clv, max_clv)
    else:
        clv_range = st.slider(
            "Predicted CLV range",
            min_value=min_clv,
            max_value=max_clv,
            value=(min_clv, max_clv)
        )

    max_recency = int(
        max(1, df["RecencyDays"].max())
    )

    recency_limit = st.slider(
        "Maximum recency (days)",
        min_value=1,
        max_value=max_recency,
        value=max_recency
    )

    st.divider()

    st.caption("Project 130 · Predictive E-Commerce Analytics")


# =========================================================
# 6. APPLY GLOBAL FILTERS
# =========================================================

filtered = df[
    df["Segment"].isin(selected_segments)
    & df["PredictedCLV"].between(
        clv_range[0], clv_range[1]
    )
    & (df["RecencyDays"] <= recency_limit)
].copy()


# =========================================================
# 7. HEADER
# =========================================================

st.markdown(
    '<div class="main-title">Customer Intelligence Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predictive customer lifetime value · Behavioral analytics · '
    'Retention prioritisation'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    f"Showing {len(filtered):,} of {len(df):,} customers"
)


if filtered.empty:

    st.warning(
        "No customers match the selected filters. "
        "Change the sidebar filters to continue."
    )

    st.stop()


# =========================================================
# 8. OVERVIEW
# =========================================================

if page == "Overview":

    section(
        "Executive overview",
        "A high-level view of customer value and portfolio composition."
    )

    total_customers = len(filtered)

    total_clv = filtered["PredictedCLV"].sum()

    avg_clv = filtered["PredictedCLV"].mean()

    avg_recency = filtered["RecencyDays"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Customers",
        number(total_customers)
    )

    col2.metric(
        "Predicted future spend",
        money(total_clv)
    )

    col3.metric(
        "Average predicted value",
        money(avg_clv)
    )

    col4.metric(
        "Average recency",
        f"{avg_recency:.1f} days"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        section("Customer segment distribution")

        segment_data = (
            filtered.groupby("Segment")
            .size()
            .reset_index(name="Customers")
        )

        segment_chart = alt.Chart(
            segment_data
        ).mark_arc(
            innerRadius=75
        ).encode(
            theta=alt.Theta("Customers:Q"),
            color=alt.Color(
                "Segment:N",
                sort=SEGMENT_ORDER,
                legend=alt.Legend(title="Segment")
            ),
            tooltip=[
                "Segment",
                "Customers"
            ]
        ).properties(
            height=330
        )

        st.altair_chart(
            segment_chart,
            width="stretch"
        )

    with right:

        section("Predicted value by segment")

        segment_value = (
            filtered.groupby("Segment")["PredictedCLV"]
            .sum()
            .reset_index()
        )

        value_chart = alt.Chart(
            segment_value
        ).mark_bar(
            cornerRadiusEnd=6
        ).encode(
            x=alt.X(
                "PredictedCLV:Q",
                title="Predicted value"
            ),
            y=alt.Y(
                "Segment:N",
                sort=SEGMENT_ORDER,
                title=None
            ),
            color="Segment:N",
            tooltip=[
                "Segment",
                alt.Tooltip(
                    "PredictedCLV:Q",
                    format=",.2f"
                )
            ]
        ).properties(
            height=330
        )

        st.altair_chart(
            value_chart,
            width="stretch"
        )

    st.divider()

    section("Top customers by predicted value")

    top = filtered.nlargest(
        10, "PredictedCLV"
    )

    display_columns = [
        "CustomerID",
        "PredictedCLV",
        "Segment"
    ]

    if "RetentionAction" in top.columns:
        display_columns.append("RetentionAction")

    st.dataframe(
        top[display_columns],
        width="stretch",
        hide_index=True
    )


# =========================================================
# 9. CLV ANALYTICS
# =========================================================

elif page == "CLV Analytics":

    section(
        "Customer lifetime value analytics",
        "Explore the distribution and ranking of predicted future spend."
    )

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "Total predicted value",
            money(filtered["PredictedCLV"].sum())
        )

    with c2:

        st.metric(
            "Median predicted value",
            money(filtered["PredictedCLV"].median())
        )

    st.divider()

    section("Predicted CLV distribution")

    hist = alt.Chart(
        filtered
    ).mark_bar(
        opacity=0.85
    ).encode(
        x=alt.X(
            "PredictedCLV:Q",
            bin=alt.Bin(maxbins=30),
            title="Predicted future spend"
        ),
        y=alt.Y(
            "count():Q",
            title="Number of customers"
        ),
        tooltip=[
            alt.Tooltip("count():Q", title="Customers")
        ]
    ).properties(
        height=350
    )

    st.altair_chart(hist, width="stretch")

    st.divider()

    section("Customer value ranking")

    ranked = filtered.sort_values(
        "PredictedCLV",
        ascending=False
    ).copy()

    ranked["Rank"] = range(1, len(ranked) + 1)

    ranked["CumulativeValue"] = (
        ranked["PredictedCLV"].cumsum()
    )

    ranked["CumulativeShare"] = (
        ranked["CumulativeValue"]
        / max(ranked["PredictedCLV"].sum(), 1)
        * 100
    )

    ranking_chart = alt.Chart(
        ranked.head(100)
    ).mark_line(
        point=True
    ).encode(
        x=alt.X("Rank:Q", title="Customer rank"),
        y=alt.Y(
            "CumulativeShare:Q",
            title="Cumulative value share (%)"
        ),
        tooltip=[
            "Rank",
            alt.Tooltip(
                "CumulativeShare:Q",
                format=".2f"
            )
        ]
    ).properties(
        height=320
    )

    st.altair_chart(
        ranking_chart,
        width="stretch"
    )

    st.download_button(
        "Download CLV rankings",
        ranked.to_csv(index=False).encode("utf-8"),
        file_name="customer_clv_rankings.csv",
        mime="text/csv"
    )


# =========================================================
# 10. RFM ANALYSIS
# =========================================================

elif page == "RFM Analysis":

    section(
        "RFM behavioral analysis",
        "Understand customers through Recency, Frequency and Monetary value."
    )

    required = [
        "RecencyDays",
        "PurchaseFrequency",
        "TotalSpend"
    ]

    if not set(required).issubset(filtered.columns):

        st.error("Required RFM columns are unavailable.")

    else:

        a, b, c = st.columns(3)

        a.metric(
            "Average recency",
            f"{filtered['RecencyDays'].mean():.1f} days"
        )

        b.metric(
            "Average purchase frequency",
            f"{filtered['PurchaseFrequency'].mean():.2f}"
        )

        c.metric(
            "Average historical spend",
            money(filtered["TotalSpend"].mean())
        )

        st.divider()

        left, right = st.columns(2)

        with left:

            section("Recency distribution")

            recency_chart = alt.Chart(
                filtered
            ).mark_bar().encode(
                x=alt.X(
                    "RecencyDays:Q",
                    bin=alt.Bin(maxbins=25),
                    title="Days since last purchase"
                ),
                y=alt.Y(
                    "count():Q",
                    title="Customers"
                ),
                tooltip=[
                    alt.Tooltip(
                        "count():Q",
                        title="Customers"
                    )
                ]
            ).properties(height=300)

            st.altair_chart(
                recency_chart,
                width="stretch"
            )

        with right:

            section("Purchase frequency")

            frequency_chart = alt.Chart(
                filtered
            ).mark_bar().encode(
                x=alt.X(
                    "PurchaseFrequency:Q",
                    bin=alt.Bin(maxbins=25),
                    title="Number of purchases"
                ),
                y=alt.Y(
                    "count():Q",
                    title="Customers"
                ),
                tooltip=[
                    alt.Tooltip(
                        "count():Q",
                        title="Customers"
                    )
                ]
            ).properties(height=300)

            st.altair_chart(
                frequency_chart,
                width="stretch"
            )

        st.divider()

        section("Frequency versus monetary value")

        scatter = alt.Chart(
            filtered.sample(
                min(1500, len(filtered)),
                random_state=42
            )
        ).mark_circle(
            size=65,
            opacity=0.55
        ).encode(
            x=alt.X(
                "PurchaseFrequency:Q",
                title="Purchase frequency"
            ),
            y=alt.Y(
                "TotalSpend:Q",
                title="Historical total spend"
            ),
            color="Segment:N",
            tooltip=[
                "CustomerID",
                "PurchaseFrequency",
                "TotalSpend",
                "RecencyDays",
                "Segment"
            ]
        ).interactive().properties(
            height=400
        )

        st.altair_chart(
            scatter,
            width="stretch"
        )

        st.caption(
            "RFM values describe historical customer behaviour. "
            "They are not churn probabilities."
        )


# =========================================================
# 11. SEGMENTS & RETENTION
# =========================================================

elif page == "Segments & Retention":

    section(
        "Retention prioritisation engine",
        "Identify valuable customers and review recommended retention actions."
    )

    summary = (
        filtered.groupby("Segment")
        .agg(
            Customers=("CustomerID", "count"),
            AverageCLV=("PredictedCLV", "mean"),
            TotalCLV=("PredictedCLV", "sum")
        )
        .reindex(SEGMENT_ORDER)
        .fillna(0)
        .reset_index()
    )

    st.dataframe(
        summary,
        width="stretch",
        hide_index=True
    )

    st.divider()

    section("Retention priority list")

    priority = filtered.sort_values(
        "PredictedCLV",
        ascending=False
    )

    columns = [
        "CustomerID",
        "PredictedCLV",
        "Segment",
        "RecencyDays",
        "PurchaseFrequency"
    ]

    if "RetentionAction" in priority.columns:
        columns.append("RetentionAction")

    st.dataframe(
        priority[columns].head(100),
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Export retention priority list",
        priority.to_csv(index=False).encode("utf-8"),
        file_name="retention_priority_list.csv",
        mime="text/csv",
        type="primary"
    )

    st.divider()

    section("Recommended actions")

    actions = {
        "Platinum": (
            "Prioritise loyalty, VIP recognition and exclusive offers."
        ),
        "Gold": (
            "Encourage repeat purchases and strengthen engagement."
        ),
        "Silver": (
            "Use relevant product recommendations and purchase incentives."
        ),
        "At-Risk / Low Yield": (
            "Review inactivity and consider appropriate re-engagement."
        )
    }

    for segment in SEGMENT_ORDER:

        st.markdown(f"**{segment}**")

        st.write(actions[segment])

    st.info(
        "These are rule-based retention recommendations. "
        "The system does not currently calculate a trained churn probability "
        "or send marketing campaigns."
    )


# =========================================================
# 12. CUSTOMER EXPLORER
# =========================================================

elif page == "Customer Explorer":

    section(
        "Customer explorer",
        "Search, inspect and export individual customer records."
    )

    customer_search = st.text_input(
        "Search by Customer ID",
        placeholder="Enter a customer ID..."
    )

    explorer = filtered.copy()

    if customer_search.strip():

        explorer = explorer[
            explorer["CustomerID"].astype(str)
            .str.contains(
                customer_search.strip(),
                case=False,
                na=False
            )
        ]

    st.caption(
        f"{len(explorer):,} matching customer records"
    )

    st.dataframe(
        explorer,
        width="stretch",
        hide_index=True
    )

    if not explorer.empty:

        st.divider()

        selected_id = st.selectbox(
            "Select a customer for detailed analysis",
            explorer["CustomerID"].tolist()
        )

        customer = explorer[
            explorer["CustomerID"] == selected_id
        ].iloc[0]

        st.subheader(f"Customer {selected_id}")

        x, y, z = st.columns(3)

        x.metric(
            "Predicted CLV",
            money(customer["PredictedCLV"])
        )

        y.metric(
            "Segment",
            str(customer["Segment"])
        )

        z.metric(
            "Recency",
            f"{customer['RecencyDays']} days"
        )

        if "RetentionAction" in customer.index:

            st.info(
                f"Recommended action: {customer['RetentionAction']}"
            )

    st.download_button(
        "Export filtered customers",
        explorer.to_csv(index=False).encode("utf-8"),
        file_name="filtered_customers.csv",
        mime="text/csv"
    )


# =========================================================
# 13. DATA & MODEL
# =========================================================

elif page == "Data & Model":

    section(
        "Data quality and model information",
        "Inspect the underlying dataset and model artefacts."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Customer records",
        number(len(df))
    )

    col2.metric(
        "Feature columns",
        number(len(df.columns))
    )

    col3.metric(
        "Missing cells",
        number(df.isna().sum().sum())
    )

    st.divider()

    section("Model artefact")

    if MODEL_FILE.exists():

        st.success("Trained model file found.")

        st.write(
            f"Model location: `{MODEL_FILE.relative_to(ROOT)}`"
        )

    else:

        st.warning("Trained model file not found.")

    st.info(
        "Current trained model target: FutureSpend3M. "
        "This represents three-month future spend, not a validated "
        "180–360-day CLV forecast."
    )

    st.divider()

    section("Dataset preview")

    st.dataframe(
        df.head(100),
        width="stretch",
        hide_index=True
    )

    st.divider()

    section("Missing value report")

    missing = (
        df.isna()
        .sum()
        .reset_index()
    )

    missing.columns = [
        "Column",
        "Missing Values"
    ]

    missing = missing.sort_values(
        "Missing Values",
        ascending=False
    )

    st.dataframe(
        missing,
        width="stretch",
        hide_index=True
    )


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.caption(
    "PROJECT 130 | Predictive E-Commerce Customer Lifetime Value "
    "& Behavioral Retention Engine"
)

st.caption(
    "Analytics are based on the available historical transaction "
    "features and trained future-spend model."
)