import streamlit as st
import pandas as pd

from evaluation import evaluate_rag
from test_dataset import test_data


st.set_page_config(
    page_title="RAG Evaluation",
    page_icon="📊",
    layout="wide"
)

st.title("📊 RAG Evaluation Dashboard")

st.write(
    "Evaluate retrieval performance using "
    "Precision@K, Recall@K and MRR."
)

st.divider()

k = st.slider(
    "Select K",
    min_value=1,
    max_value=4,
    value=4
)

if st.button("Evaluate RAG", type="primary"):

    results = evaluate_rag(test_data, k)

    df = pd.DataFrame(results)

    st.subheader("Evaluation Results")

    st.dataframe(df, use_container_width=True)

    # Average metrics
    avg_precision = df["precision"].mean()
    avg_recall = df["recall"].mean()
    avg_mrr = df["mrr"].mean()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Precision",
        f"{avg_precision:.2%}"
    )

    col2.metric(
        "Average Recall",
        f"{avg_recall:.2%}"
    )

    col3.metric(
        "Mean Reciprocal Rank",
        f"{avg_mrr:.2%}"
    )

    st.subheader("Metric Comparison")

    chart_data = pd.DataFrame({
        "Metric": [
            "Precision",
            "Recall",
            "MRR"
        ],

        "Score": [
            avg_precision,
            avg_recall,
            avg_mrr
        ]
    })

    st.bar_chart(
        chart_data.set_index("Metric")
    )

    st.success("Evaluation completed!")