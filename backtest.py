import numpy as np
import pandas as pd

from ingest import fetch_de_lu_prices, run_data_quality_checks
from optimizer import optimize_bess_dispatch


def naive_percentile_dispatch(
    prices_eur_mwh: pd.Series,
    power_mw: float = 10.0,
    energy_mwh: float = 20.0,
    round_trip_eff: float = 0.88,
    initial_soc_mwh: float = 10.0,
    min_soc_frac: float = 0.10,
    max_soc_frac: float = 0.90,
    dt_hours: float = 1.0,
    low_q: float = 0.25,
    high_q: float = 0.75,
) -> pd.DataFrame:
    """
    Simple rule-based baseline: charge in low-price quantiles, discharge in high-price quantiles.
    """
    prices = np.asarray(prices_eur_mwh, dtype=float)
    q_low = np.quantile(prices, low_q)
    q_high = np.quantile(prices, high_q)

    eta_c = np.sqrt(round_trip_eff)
    eta_d = np.sqrt(round_trip_eff)
    soc_min = energy_mwh * min_soc_frac
    soc_max = energy_mwh * max_soc_frac

    soc = initial_soc_mwh
    rows = []

    for p in prices:
        charge_mw = 0.0
        discharge_mw = 0.0

        if p <= q_low and soc < soc_max:
            room = (soc_max - soc) / (eta_c * dt_hours)
            charge_mw = min(power_mw, room)
            soc = min(soc_max, soc + eta_c * charge_mw * dt_hours)
        elif p >= q_high and soc > soc_min:
            avail = (soc - soc_min) * eta_d / dt_hours
            discharge_mw = min(power_mw, avail)
            soc = max(soc_min, soc - (discharge_mw * dt_hours) / eta_d)

        net_mwh = (discharge_mw - charge_mw) * dt_hours
        rows.append({
            "price_eur_mwh": p,
            "charge_mw": charge_mw,
            "discharge_mw": discharge_mw,
            "net_mwh": net_mwh,
            "soc_mwh": soc,
            "cashflow_eur": p * net_mwh,
        })

    return pd.DataFrame(rows)


def run_backtest(
    start_date: str = "2026-11-01",
    end_date: str = "2026-11-07",
    energy_mwh: float = 20.0,
) -> dict:
    df = fetch_de_lu_prices(start_date, end_date)
    qa = run_data_quality_checks(df)

    opt_df = optimize_bess_dispatch(
        df["price_eur_mwh"],
        energy_mwh=energy_mwh,
        initial_soc_mwh=energy_mwh * 0.5,
        terminal_soc_mwh=energy_mwh * 0.5,
    )
    opt_df["timestamp_cet"] = df["timestamp_cet"].values

    naive_df = naive_percentile_dispatch(
        df["price_eur_mwh"],
        energy_mwh=energy_mwh,
        initial_soc_mwh=energy_mwh * 0.5,
    )
    naive_df["timestamp_cet"] = df["timestamp_cet"].values

    opt_cashflow = float(opt_df["cashflow_eur"].sum())
    naive_cashflow = float(naive_df["cashflow_eur"].sum())
    uplift_eur = opt_cashflow - naive_cashflow
    opt_cycles = float(opt_df["discharge_mw"].sum() / energy_mwh)
    naive_cycles = float(naive_df["discharge_mw"].sum() / energy_mwh)

    return {
        "qa": qa,
        "opt_df": opt_df,
        "naive_df": naive_df,
        "opt_cashflow_eur": opt_cashflow,
        "naive_cashflow_eur": naive_cashflow,
        "uplift_eur": uplift_eur,
        "opt_cycles": opt_cycles,
        "naive_cycles": naive_cycles,
    }


if __name__ == "__main__":
    summary = run_backtest()
    print(f"Data source: {summary['qa']['source']} | Rows: {summary['qa']['row_count']}")
    print(f"Naive cashflow (EUR):     {summary['naive_cashflow_eur']:,.2f} ({summary['naive_cycles']:.2f} eq. cycles)")
    print(f"Optimised cashflow (EUR): {summary['opt_cashflow_eur']:,.2f} ({summary['opt_cycles']:.2f} eq. cycles)")
    print(f"Uplift vs. naive (EUR):   {summary['uplift_eur']:+,.2f}")
