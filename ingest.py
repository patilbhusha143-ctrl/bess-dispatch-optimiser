import pathlib
import time
import numpy as np
import pandas as pd
import requests

DATA_DIR = pathlib.Path("data")
DATA_DIR.mkdir(exist_ok=True)


def _generate_fallback_prices(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Deterministic hourly DE-LU-like day-ahead price series for offline/503 development.
    """
    start_ts = pd.Timestamp(start_date, tz="Europe/Berlin")
    end_ts = pd.Timestamp(end_date, tz="Europe/Berlin") + pd.Timedelta(hours=23)
    idx = pd.date_range(start_ts, end_ts, freq="h")

    rng = np.random.default_rng(42)
    hour = idx.hour.to_numpy()
    # Morning & evening peaks + occasional midday solar/wind dip (including rare negative hours)
    base = (
        75.0
        + 28.0 * np.exp(-((hour - 8) ** 2) / 8.0)
        + 36.0 * np.exp(-((hour - 19) ** 2) / 9.0)
        - 22.0 * np.exp(-((hour - 13) ** 2) / 10.0)
    )
    noise = rng.normal(0.0, 12.0, size=len(idx))
    prices = np.round(base + noise, 2)

    df = pd.DataFrame({
        "unix_seconds": (idx.tz_convert("UTC").astype("int64") // 10**9),
        "price_eur_mwh": prices,
        "timestamp_utc": idx.tz_convert("UTC"),
        "timestamp_cet": idx,
        "source": "synthetic_fallback_503",
    })
    return df


def fetch_de_lu_prices(start_date: str, end_date: str, allow_fallback: bool = True) -> pd.DataFrame:
    """
    Fetch German/Luxembourg (DE-LU) day-ahead prices from Energy-Charts API.
    Dates format: 'YYYY-MM-DD'
    """
    cache_file = DATA_DIR / f"de_lu_prices_{start_date}_{end_date}.csv"
    if cache_file.exists():
        print(f"Loading cached data from {cache_file}")
        return pd.read_csv(cache_file, parse_dates=["timestamp_utc", "timestamp_cet"])

    url = "https://api.energy-charts.info/price"
    params = {
        "bzn": "DE-LU",
        "start": start_date,
        "end": end_date,
    }

    last_err = None
    for attempt in range(1, 4):
        try:
            response = requests.get(url, params=params, timeout=30)
            if response.status_code == 503 and attempt < 3:
                wait_s = attempt * 3
                print(f"API returned 503 (attempt {attempt}/3). Retrying in {wait_s}s...")
                time.sleep(wait_s)
                continue
            response.raise_for_status()
            payload = response.json()

            df = pd.DataFrame({
                "unix_seconds": payload["unix_seconds"],
                "price_eur_mwh": payload["price"],
            })
            df["timestamp_utc"] = pd.to_datetime(df["unix_seconds"], unit="s", utc=True)
            df["timestamp_cet"] = df["timestamp_utc"].dt.tz_convert("Europe/Berlin")
            df["source"] = "energy_charts_api"

            df.to_csv(cache_file, index=False)
            print(f"Saved {len(df)} rows to {cache_file}")
            return df
        except requests.RequestException as exc:
            last_err = exc

    if allow_fallback:
        print(f"Energy-Charts unavailable ({last_err}). Using synthetic fallback series.")
        df = _generate_fallback_prices(start_date, end_date)
        df.to_csv(cache_file, index=False)
        return df

    raise last_err


def run_data_quality_checks(df: pd.DataFrame) -> dict:
    """
    Operational QA checks tailored for TSO / short-term power market feeds.
    """
    diffs = df["timestamp_utc"].sort_values().diff().dropna()
    expected_step = diffs.mode().iloc[0] if not diffs.empty else pd.Timedelta(hours=1)

    return {
        "row_count": len(df),
        "expected_resolution": str(expected_step),
        "missing_prices": int(df["price_eur_mwh"].isna().sum()),
        "duplicate_timestamps": int(df["timestamp_utc"].duplicated().sum()),
        "time_gaps": int((diffs > expected_step).sum()),
        "negative_price_intervals": int((df["price_eur_mwh"] < 0).sum()),
        "min_price_eur_mwh": float(df["price_eur_mwh"].min()),
        "max_price_eur_mwh": float(df["price_eur_mwh"].max()),
        "source": str(df["source"].iloc[0]) if "source" in df.columns and len(df) else "unknown",
    }


if __name__ == "__main__":
    df = fetch_de_lu_prices("2026-11-01", "2026-11-07")
    qa = run_data_quality_checks(df)
    print("\n--- Data Quality Report ---")
    for k, v in qa.items():
        print(f"{k}: {v}")
