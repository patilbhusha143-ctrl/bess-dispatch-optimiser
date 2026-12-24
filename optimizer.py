import numpy as np
import pandas as pd
import pyomo.environ as pyo


def optimize_bess_dispatch(
    prices_eur_mwh: pd.Series,
    power_mw: float = 10.0,
    energy_mwh: float = 20.0,
    round_trip_eff: float = 0.88,
    initial_soc_mwh: float = 10.0,
    min_soc_frac: float = 0.10,
    max_soc_frac: float = 0.90,
    dt_hours: float = 1.0,
    terminal_soc_mwh: float | None = None,
    solver_name: str = "highs",
) -> pd.DataFrame:
    """
    Solve deterministic arbitrage dispatch for a BESS over a price series.
    Positive revenue means net profit from discharging minus charging costs.
    """
    prices = np.asarray(prices_eur_mwh, dtype=float)
    n = len(prices)
    if n == 0:
        raise ValueError("prices_eur_mwh must not be empty")

    eta_c = np.sqrt(round_trip_eff)
    eta_d = np.sqrt(round_trip_eff)
    soc_min = energy_mwh * min_soc_frac
    soc_max = energy_mwh * max_soc_frac

    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, n - 1)

    model.charge_mw = pyo.Var(model.T, bounds=(0.0, power_mw))
    model.discharge_mw = pyo.Var(model.T, bounds=(0.0, power_mw))
    model.soc_mwh = pyo.Var(model.T, bounds=(soc_min, soc_max))

    def soc_rule(m, t):
        prev_soc = initial_soc_mwh if t == 0 else m.soc_mwh[t - 1]
        return m.soc_mwh[t] == (
            prev_soc
            + eta_c * m.charge_mw[t] * dt_hours
            - (m.discharge_mw[t] * dt_hours) / eta_d
        )

    model.soc_balance = pyo.Constraint(model.T, rule=soc_rule)

    if terminal_soc_mwh is not None:
        model.terminal_soc = pyo.Constraint(expr=model.soc_mwh[n - 1] == terminal_soc_mwh)

    # Small cycling tie-breaker prevents simultaneous charge/discharge noise at zero spread
    cycle_eps = 1e-3
    model.obj = pyo.Objective(
        expr=sum(
            prices[t] * (model.discharge_mw[t] - model.charge_mw[t]) * dt_hours
            - cycle_eps * (model.charge_mw[t] + model.discharge_mw[t])
            for t in model.T
        ),
        sense=pyo.maximize,
    )

    solver = pyo.SolverFactory(solver_name)
    result = solver.solve(model, tee=False)
    if result.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError(f"Solver did not reach optimality: {result.solver.termination_condition}")

    charge = np.array([pyo.value(model.charge_mw[t]) for t in model.T])
    discharge = np.array([pyo.value(model.discharge_mw[t]) for t in model.T])
    soc = np.array([pyo.value(model.soc_mwh[t]) for t in model.T])

    net_mwh = (discharge - charge) * dt_hours
    cashflow_eur = prices * net_mwh

    return pd.DataFrame({
        "price_eur_mwh": prices,
        "charge_mw": charge,
        "discharge_mw": discharge,
        "net_mwh": net_mwh,
        "soc_mwh": soc,
        "cashflow_eur": cashflow_eur,
    })


if __name__ == "__main__":
    from ingest import fetch_de_lu_prices

    df = fetch_de_lu_prices("2026-11-01", "2026-11-07")
    res = optimize_bess_dispatch(df["price_eur_mwh"], terminal_soc_mwh=10.0)
    print(f"Total arbitrage cashflow (EUR): {res['cashflow_eur'].sum():,.2f}")
    print(f"Max SOC (MWh): {res['soc_mwh'].max():.2f} | Min SOC (MWh): {res['soc_mwh'].min():.2f}")
    print(res.head(6).to_string(index=False))
