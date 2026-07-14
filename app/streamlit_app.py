from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from trade_analyzer.config import PipelineConfig
from trade_analyzer.pipeline import PipelineRun, run_pipeline


st.set_page_config(page_title="My Trade Analyzer Bot", layout="wide")
st.title("My Trade Analyzer Bot")
st.caption("Historical US equity analysis, next-day price modeling, and reproducible reporting.")
st.info("For research and analytical support only; not investment advice.")


def _parse_tickers(raw_value: str) -> list[str]:
    return [ticker.strip().upper() for ticker in raw_value.split(",") if ticker.strip()]


with st.sidebar:
    st.header("Run configuration")
    tickers_value = st.text_input("Tickers", value="AAPL,MSFT")
    start_date = st.date_input("Start date", value=pd.Timestamp("2024-01-02")).isoformat()
    end_date = st.date_input("End date", value=pd.Timestamp("2024-03-29")).isoformat()
    data_source = st.selectbox("Data source", options=["yfinance", "fixture"], index=0)
    output_dir = st.text_input("Output directory", value="artifacts/runs")
    feature_window = st.slider("Feature window", min_value=2, max_value=20, value=5)
    run_button = st.button("Download and run pipeline", type="primary")


if run_button:
    config = PipelineConfig(
        tickers=_parse_tickers(tickers_value),
        start_date=start_date,
        end_date=end_date,
        data_source=data_source,
        output_dir=output_dir,
        feature_window=feature_window,
    )
    try:
        with st.spinner("Running pipeline..."):
            st.session_state["latest_run"] = run_pipeline(
                config,
                download_mode="fixture" if data_source == "fixture" else "yfinance",
            )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Run failed: {exc}")

latest_run: PipelineRun | None = st.session_state.get("latest_run")

if latest_run is None:
    st.subheader("Ready to run")
    st.write("Use the sidebar to download data and generate a report.")
    st.stop()

st.subheader("Latest run")
col1, col2, col3 = st.columns(3)
col1.metric("Tickers", len(latest_run.config.tickers))
col2.metric("Rows", latest_run.quality_report.row_count)
col3.metric("Aggregate RMSE", f"{latest_run.metrics.loc['aggregate', 'rmse']:.4f}")

quality_col, comparison_col = st.columns(2)
with quality_col:
    st.markdown("### Data quality")
    st.json(asdict(latest_run.quality_report))
with comparison_col:
    st.markdown("### Model comparison")
    st.dataframe(latest_run.model_comparison, use_container_width=True)

st.markdown("### Prediction preview")
primary_predictions = next(result.predictions for result in latest_run.model_results if result.model_name == "random_forest")
st.dataframe(primary_predictions.head(20), use_container_width=True)

chart_frame = latest_run.model_comparison.copy()
chart_frame["metric_label"] = chart_frame["model"]
figure = px.bar(chart_frame, x="metric_label", y="rmse", title="RMSE by model", color="model")
st.plotly_chart(figure, use_container_width=True)

st.markdown("### Report artifacts")
for name, path in latest_run.report_paths.items():
    st.write(f"**{name}**: `{path}`")

with st.expander("Markdown report preview"):
    markdown_report = Path(latest_run.report_paths["markdown"]).read_text(encoding="utf-8")
    st.code(markdown_report, language="markdown")
wn_report, language="markdown")
