import pandas as pd
from src.optimizer import optimize_bess_dispatch


def test_soc_bounds_and_finite_cashflow():
    prices = pd.Series([40.0, 45.0, 90.0, 110.0, 50.0, 95.0, 60.0, 85.0])
    energy_mwh = 20.0
    min_frac, max_frac = 0.10, 0.90

    res = optimize_bess_dispatch(
        prices,
        power_mw=10.0,
        energy_mwh=energy_mwh,
        min_soc_frac=min_frac,
        max_soc_frac=max_frac,
        initial_soc_mwh=10.0,
        terminal_soc_mwh=10.0,
    )

    assert len(res) == len(prices)
    assert res["soc_mwh"].min() >= energy_mwh * min_frac - 1e-6
    assert res["soc_mwh"].max() <= energy_mwh * max_frac + 1e-6
    assert res["cashflow_eur"].notna().all()
