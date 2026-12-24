# DE-LU Battery Dispatch Optimiser & QA

Prototype short-term BESS arbitrage model and operational data-quality wrapper built with Python, Pyomo, HiGHS, and Streamlit.

## What It Does
- Ingestion & QA (src/ingest.py): Pulls DE-LU day-ahead prices from Energy-Charts with retry/cache handling and a synthetic fallback on 503.
- Dispatch Optimiser (src/optimizer.py): Solves a deterministic LP in Pyomo + HiGHS under power, SOC, efficiency, and terminal-SOC constraints.
- Backtest (src/backtest.py): Compares optimal dispatch against a simple quantile rule-based baseline.
- Dashboard (app.py): Interactive price and SOC view with KPIs and data-quality diagnostics.

## Key Assumptions & Limitations
- Deterministic price series (perfect foresight over the selected window; no rolling forecast error).
- Simplified BESS physics (no cycle-degradation cost, intraday liquidity limits, or TSO imbalance fees).
- Uses synthetic fallback data when Energy-Charts returns 503.

## Run Locally
1. Create and activate .venv, then install: requests pandas pyomo highspy streamlit plotly pytest
2. Start app: $env:PYTHONPATH="."; streamlit run app.py
3. Run tests: $env:PYTHONPATH="."; pytest
