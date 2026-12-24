import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.backtest import run_backtest

st.set_page_config(page_title="BESS Dispatch Optimiser", layout="wide")
st.title("DE-LU Battery Dispatch Optimiser & QA")
st.caption("Deterministic Pyomo/HiGHS arbitrage backtest vs. naive quantile baseline")

with st.sidebar:
    st.header("Inputs")
    start_date = st.text_input("Start Date", "2026-11-01")
    end_date = st.text_input("End Date", "2026-11-07")
    energy_mwh = st.slider("Battery Capacity (MWh)", min_value=10.0, max_value=100.0, value=20.0, step=5.0)

summary = run_backtest(start_date=start_date, end_date=end_date, energy_mwh=energy_mwh)
qa = summary["qa"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Optimised Cashflow", f"EUR {summary['opt_cashflow_eur']:,.0f}")
c2.metric("Naive Baseline", f"EUR {summary['naive_cashflow_eur']:,.0f}")
c3.metric("Uplift vs. Naive", f"EUR {summary['uplift_eur']:+,.0f}")
c4.metric("Data Source", qa["source"])

with st.expander("Data Quality Report", expanded=False):
    st.json(qa)

opt_df = summary["opt_df"]
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=("Day-Ahead Price (EUR/MWh)", "State of Charge (MWh)"),
)
fig.add_trace(
    go.Scatter(x=opt_df["timestamp_cet"], y=opt_df["price_eur_mwh"], name="Price"),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(x=opt_df["timestamp_cet"], y=opt_df["soc_mwh"], name="SOC (MWh)"),
    row=2,
    col=1,
)
fig.update_layout(height=550)
st.plotly_chart(fig, use_container_width=True)
