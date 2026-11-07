from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_utils import MODEL_DIR, read_csv_safely, clean_feature_frame
from src.predict import predict_dataframe, load_model_and_columns
from src.explain import shap_local_explanation


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="CorpSentry AI",
    #page_icon="📡",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root{--ink:#172033;--muted:#68738a;--line:#e4e9f2}
    html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
    .block-container{padding-top:1.4rem;padding-bottom:2.6rem;max-width:1400px}
    h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;color:var(--ink)}
    h1{letter-spacing:-.04em}
    [data-testid="stSidebar"]{background:linear-gradient(180deg,#101a35 0%,#172c52 100%);border-right:0}
    [data-testid="stSidebar"] *{color:#f5f7ff!important}
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section{background:#24395e;border:1px dashed #8ea4cc}
    [data-testid="stSidebar"] [data-testid="stFileUploader"] small{color:#dbe6ff!important}
    [data-testid="stSidebar"] hr{border-color:#3c5073}
    [data-testid="stMetric"]{background:#fff;border:1px solid #e5eaf3;padding:16px 18px;border-radius:16px;box-shadow:0 4px 18px rgba(25,43,77,.045)}
    [data-testid="stMetricLabel"]{color:#68738a!important}
    [data-testid="stMetricValue"]{color:#172033!important}
    div[data-testid="stDataFrame"]{border:1px solid #e5eaf3;border-radius:12px;overflow:hidden}
    .stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600}
    .hero{padding:30px 32px;border-radius:24px;background:linear-gradient(115deg,#172554 0%,#3347a8 52%,#7c3aed 100%);color:white;margin-bottom:22px}
    .hero h1{color:white!important;font-size:2.8rem!important;margin:3px 0 8px}
    .hero p{color:#e6eaff;font-size:1.02rem;max-width:760px;margin:0;line-height:1.65}
    .hero-kicker{color:#b9c7ff;font-size:.78rem;letter-spacing:.17em;font-weight:700;text-transform:uppercase}
    .hero-chip{display:inline-block;margin-top:20px;padding:7px 12px;border:1px solid #7d8ee1;background:#263b83;color:#f5f7ff;border-radius:999px;font-size:.82rem}
    .section-label{color:#6d5ce8;font-weight:700;font-size:.75rem;text-transform:uppercase;letter-spacing:.13em;margin-bottom:5px}
    .info-card{padding:19px 20px;border:1px solid #e4e9f2;border-radius:16px;background:#fff;min-height:150px;box-shadow:0 4px 18px rgba(25,43,77,.035)}
    .info-card h3{font-size:1.05rem!important;margin:0 0 7px}
    .info-card p{color:#68738a;font-size:.92rem;margin:0;line-height:1.55}
    .info-card .emoji{font-size:1.5rem;margin-bottom:12px}
    </style>
    """,
    unsafe_allow_html=True,
)

MODELS = {
    "XGBoost": "xgboost",
    "Random Forest": "random_forest",
    "Logistic Regression": "logistic_regression",
}

cols_path = MODEL_DIR / "feature_columns.json"
metrics_path = MODEL_DIR / "model_metrics.json"
info_path = MODEL_DIR / "training_info.json"

available = [
    label for label, key in MODELS.items()
    if (MODEL_DIR / f"{key}.pkl").exists()
]

if not cols_path.exists() or not available:
    st.title("Bankruptcy Radar")
    st.error("Model files are not ready yet.")
    st.code(
        "python -m pip install -r requirements.txt\n"
        "python -m src.train\n"
        "python -m streamlit run app.py"
    )
    st.stop()

with open(cols_path, encoding="utf-8") as f:
    features = json.load(f)

training_info = {}
if info_path.exists():
    with open(info_path, encoding="utf-8") as f:
        training_info = json.load(f)

model_metrics = {}
if metrics_path.exists():
    with open(metrics_path, encoding="utf-8") as f:
        model_metrics = json.load(f)

if "results" not in st.session_state:
    st.session_state.results = None
if "input" not in st.session_state:
    st.session_state.input = None
if "model" not in st.session_state:
    st.session_state.model = "xgboost"


with st.sidebar:
    st.markdown(
        """
        <div style='padding:6px 0 12px'>
          <div style='font-size:1.45rem;font-weight:700;font-family:Space Grotesk,sans-serif'>
            📡 CorpSentry AI
          </div>
          <div style='color:#bdcbed;font-size:.82rem;margin-top:5px'>
            Corporate Financial Intelligence
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Company Risk", "Explainable AI", "Early Warning"],
    )
    st.divider()
    st.markdown("**TEST A COMPANY CSV**")
    upload = st.file_uploader(
        "Upload financial data",
        type="csv",
        help="Each row should represent one company. Use a sample CSV included with the project.",
    )
    model_label = st.selectbox("Prediction model", available, index=0)
    model_name = MODELS[model_label]

    # Recompute results when the uploaded file OR selected model changes.
    if upload is not None:
        try:
            df = read_csv_safely(upload)
            result, _, _ = predict_dataframe(df, model_name)
            st.session_state.results = result
            st.session_state.input = df
            st.session_state.model = model_name
            st.success(f"Loaded {len(result)} company row(s)")
        except Exception as e:
            st.session_state.results = None
            st.error(str(e))
    else:
        st.session_state.results = None
        st.session_state.input = None
        st.session_state.model = model_name

    st.caption(f"{len(features)} financial indicators expected")

r = st.session_state.results


if page == "Dashboard":
    st.markdown(
        """
        <div class='hero'>
          <div class='hero-kicker'>Financial analytics · Early warning system</div>
          <h1>CorpSentry AI</h1>
          <p>A machine-learning project that studies company financial ratios and estimates bankruptcy risk.
          Upload a company CSV to explore predictions, risk levels and the factors behind them.</p>
          <span class='hero-chip'>XGBoost&nbsp;&nbsp; • &nbsp;&nbsp;Random Forest&nbsp;&nbsp; • &nbsp;&nbsp;Logistic Regression</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='section-label'>Dataset at a glance</div>",
        unsafe_allow_html=True,
    )
    st.markdown("### What the model was trained on")

    total = int(training_info.get("rows_used", 6819))
    nfeatures = int(training_info.get("feature_count", len(features)))
    bankrupt = int(training_info.get("bankrupt_rows", 220))
    healthy = int(training_info.get("non_bankrupt_rows", max(0, total - bankrupt)))

    a, b, c, d = st.columns(4)
    a.metric("Companies in dataset", f"{total:,}")
    b.metric("Financial indicators", nfeatures)
    c.metric("Bankrupt records", f"{bankrupt:,}")
    d.metric("Non-bankrupt records", f"{healthy:,}")

    st.caption(
        "Source: UCI Taiwanese Bankruptcy Prediction dataset. Historical model "
        "estimates are not guarantees of a company's future financial position."
    )

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown("### Dataset balance")
        pie = go.Figure(
            data=[
                go.Pie(
                    labels=["Non-bankrupt", "Bankrupt"],
                    values=[healthy, bankrupt],
                    hole=0.62,
                    marker=dict(
                        colors=["#36C9A5", "#FF6584"],
                        line=dict(color="white", width=3),
                    ),
                    textinfo="label+percent",
                    textfont=dict(size=12),
                    sort=False,
                )
            ]
        )
        pie.update_layout(
            height=315,
            margin=dict(l=8, r=8, t=8, b=8),
            showlegend=False,
            annotations=[
                dict(
                    text=f"{total:,}<br><span style='font-size:11px'>records</span>",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=19, color="#172033"),
                )
            ],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(pie, use_container_width=True, config={"displayModeBar": False})

    with right:
        st.markdown("### Model performance")
        metric_rows = []
        for label, key in MODELS.items():
            if key in model_metrics:
                m = model_metrics[key]
                metric_rows.append(
                    {
                        "Model": label,
                        "F1 score": m.get("f1"),
                        "Recall": m.get("recall"),
                        "ROC-AUC": m.get("roc_auc"),
                    }
                )

        if metric_rows:
            mdf = pd.DataFrame(metric_rows).melt(
                id_vars="Model", var_name="Metric", value_name="Score"
            )
            mdf["Score"] = pd.to_numeric(mdf["Score"], errors="coerce")
            chart = px.bar(
                mdf,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                text_auto=".2f",
                color_discrete_map={
                    "F1 score": "#7868E6",
                    "Recall": "#27B99A",
                    "ROC-AUC": "#F5A742",
                },
                category_orders={
                    "Model": ["XGBoost", "Random Forest", "Logistic Regression"]
                },
            )
            chart.update_layout(
                height=315,
                margin=dict(l=8, r=8, t=12, b=8),
                yaxis=dict(range=[0, 1], title="Score", gridcolor="#edf0f7"),
                xaxis_title=None,
                legend_title=None,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#28334a"),
            )
            chart.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Model evaluation metrics will appear here after training.")

    st.markdown("### What you can do here")
    cards = st.columns(4, gap="medium")
    card_data = [
        ("📈", "Company Risk", "View a company's estimated risk, probability and health score."),
        ("🧭", "Explainable AI", "Explore the indicators that influence model predictions."),
        ("🚦", "Early Warning", "Find high-risk and watchlist companies in your file."),
        ("📄", "CSV upload", "Analyse several companies at once using one CSV file."),
    ]
    for col, (emoji, title, desc) in zip(cards, card_data):
        with col:
            st.markdown(
                f'<div class="info-card"><div class="emoji">{emoji}</div>'
                f'<h3>{title}</h3><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )

    if r is not None:
        chosen_label = next(
            (label for label, key in MODELS.items() if key == st.session_state.model),
            st.session_state.model,
        )
        st.success(f"{len(r)} company row(s) loaded using {chosen_label}. Detailed analysis is on the other pages.")
    else:
        st.info(
            "To begin, upload a sample CSV from the project's `sample_uploads` folder "
            "in the sidebar. Detailed company analysis starts on the next pages."
        )

else:
    if r is None or st.session_state.input is None:
        st.markdown("## Upload a company CSV to begin")
        st.write(
            "Use the uploader in the sidebar. Each row should represent one company "
            "and include the required financial indicators."
        )
        st.info("Sample files are available in the `sample_uploads` folder included with this project.")
        st.stop()

    id_candidates = [
        "Company_ID", "Company ID", "Company_Name", "Company Name",
        "company_name", "Company", "ID", "id",
    ]

    def company_name(row, i):
        for col in id_candidates:
            if col in row.index and pd.notna(row[col]):
                return str(row[col])
        return f"Company {i + 1}"

    if page == "Company Risk":
        st.markdown("<div class='section-label'>Company analysis</div>", unsafe_allow_html=True)
        st.title("Company Risk")

        names = [company_name(r.iloc[i], i) for i in range(len(r))]
        idx = st.selectbox("Select company", range(len(r)), format_func=lambda i: names[i])
        row = r.iloc[idx]

        a, b, c = st.columns(3)
        a.metric("Bankruptcy probability", f"{row.Bankruptcy_Probability:.1%}")
        b.metric("Risk level", row.Risk_Level)
        c.metric("Financial health", f"{int(row.Financial_Health_Score)}/100")
        st.progress(float(row.Bankruptcy_Probability))

        if row.Risk_Level == "High":
            st.error("High risk — review the financial indicators carefully.")
        elif row.Risk_Level == "Medium":
            st.warning("Watchlist — monitor the financial indicators.")
        else:
            st.success("Low estimated risk for this model.")

        st.markdown("### Uploaded financial indicators")
        vals = st.session_state.input.iloc[idx]
        numeric = [col for col in features if col in vals.index]
        st.dataframe(
            pd.DataFrame(
                {"Financial indicator": numeric, "Value": [vals[col] for col in numeric]}
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download predictions",
            r.to_csv(index=False).encode("utf-8-sig"),
            "bankruptcy_predictions.csv",
            "text/csv",
        )

    elif page == "Explainable AI":
        st.markdown("<div class='section-label'>Model interpretation</div>", unsafe_allow_html=True)
        st.title("Explainable AI")

        model_name = st.session_state.model
        model, _ = load_model_and_columns(model_name)
        est = model.named_steps.get("model", model)

        vals = None
        if hasattr(est, "feature_importances_"):
            vals = est.feature_importances_
        elif hasattr(est, "coef_"):
            vals = np.abs(est.coef_[0])

        if vals is not None:
            imp = (
                pd.DataFrame({"Feature": features, "Importance": vals})
                .sort_values("Importance", ascending=False)
                .head(15)
            )
            st.markdown(f"### Most influential indicators · {model_label}")
            chart = px.bar(
                imp.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale=["#b9e7dc", "#6f71e8", "#7138c8"],
            )
            chart.update_layout(
                height=490,
                margin=dict(l=8, r=8, t=8, b=8),
                yaxis_title=None,
                xaxis_title="Relative importance",
                coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
            with st.expander("View importance values"):
                st.dataframe(imp, use_container_width=True, hide_index=True)

        st.caption(
            "Importance describes how the selected model uses the inputs; "
            "it does not prove that a factor causes bankruptcy."
        )

        # SHAP is available for all three supported model types.
        idx = st.selectbox(
            "Company row for SHAP",
            range(len(r)),
            format_func=lambda i: company_name(r.iloc[i], i),
            key="shap_company",
        )

        if st.button("Generate SHAP explanation"):
            try:
                X, _ = clean_feature_frame(st.session_state.input, features)

                explanation = shap_local_explanation(
                    model, X, row_index=idx, limit=12
                )

                st.markdown("### Individual prediction explanation")
                chart_data = explanation.sort_values("SHAP_Value")
                chart = px.bar(
                    chart_data,
                    x="SHAP_Value",
                    y="Feature",
                    orientation="h",
                    color="SHAP_Value",
                    color_continuous_scale=["#3978d4", "#b9e7dc", "#c43d55"],
                    labels={
                        "SHAP_Value": "SHAP value",
                        "Feature": "Financial indicator",
                    },
                )
                chart.update_layout(
                    height=450,
                    coloraxis_showscale=False,
                    xaxis_title="SHAP value (model output scale)",
                    yaxis_title=None,
                )
                st.plotly_chart(chart, use_container_width=True)
                st.dataframe(
                    explanation.rename(
                        columns={
                            "SHAP_Value": "SHAP value",
                            "Company_Value": "Company value",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "Positive SHAP values push the model output toward bankruptcy; "
                    "negative values push it away. Logistic Regression SHAP values "
                    "typically explain log-odds, not direct probability changes."
                )
            except Exception as e:
                st.warning(f"SHAP could not be generated: {e}")

    else:  # Early Warning
        st.markdown("<div class='section-label'>Monitoring</div>", unsafe_allow_html=True)
        st.title("Early Warning")

        high = r[r.Risk_Level == "High"]
        medium = r[r.Risk_Level == "Medium"]
        low = r[r.Risk_Level == "Low"]

        a, b, c = st.columns(3)
        a.metric("High risk", len(high))
        b.metric("Watchlist", len(medium))
        c.metric("Low risk", len(low))

        dist = (
            r["Risk_Level"]
            .value_counts()
            .reindex(["Low", "Medium", "High"], fill_value=0)
            .reset_index()
        )
        dist.columns = ["Risk level", "Companies"]
        chart = px.bar(
            dist,
            x="Risk level",
            y="Companies",
            color="Risk level",
            text="Companies",
            color_discrete_map={
                "Low": "#29b99a",
                "Medium": "#f5a742",
                "High": "#f05d78",
            },
            category_orders={"Risk level": ["Low", "Medium", "High"]},
        )
        chart.update_layout(
            height=300,
            margin=dict(l=8, r=8, t=10, b=8),
            showlegend=False,
            xaxis_title=None,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})

        attention = r[r.Risk_Level.isin(["High", "Medium"])].sort_values(
            "Bankruptcy_Probability", ascending=False
        )
        st.markdown("### Companies to review")

        if attention.empty:
            st.success("No medium- or high-risk rows in this upload.")
        else:
            show = (
                [col for col in id_candidates if col in attention.columns][:1]
                + [
                    "Bankruptcy_Probability",
                    "Risk_Level",
                    "Financial_Health_Score",
                    "Early_Warning",
                ]
            )
            st.dataframe(attention[show], use_container_width=True, hide_index=True)
            st.download_button(
                "Download watchlist",
                attention.to_csv(index=False).encode("utf-8-sig"),
                "early_warning.csv",
                "text/csv",
            )
