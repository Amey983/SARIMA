from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


DATA_URL = (
    "https://raw.githubusercontent.com/panambY/Store_Item_Demand/master/data/train.csv"
)

ITEM_ALIASES = {
    1: "Smartphones",
    2: "Laptops",
    3: "Wireless_Earbuds",
}

DIWALI_DATES = {
    2013: "2013-11-03",
    2014: "2014-10-23",
    2015: "2015-11-11",
    2016: "2016-10-30",
    2017: "2017-10-19",
    2018: "2018-11-07",
    2019: "2019-10-27",
    2020: "2020-11-14",
    2021: "2021-11-04",
    2022: "2022-10-24",
    2023: "2023-11-12",
    2024: "2024-10-31",
    2025: "2025-10-20",
    2026: "2026-11-08",
}


@dataclass(frozen=True)
class ForecastConfig:
    data_url: str = DATA_URL
    target_year: int = 2018
    diwali_window_days: int = 14
    output_dir: Path = Path("outputs")


def parse_args() -> ForecastConfig:
    parser = argparse.ArgumentParser(
        description="Forecast Diwali-season electronics demand with SARIMA."
    )
    parser.add_argument("--data-url", default=DATA_URL)
    parser.add_argument("--target-year", type=int, default=2018)
    parser.add_argument("--diwali-window-days", type=int, default=14)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    return ForecastConfig(
        data_url=args.data_url,
        target_year=args.target_year,
        diwali_window_days=args.diwali_window_days,
        output_dir=args.output_dir,
    )


def load_daily_item_demand(data_url: str) -> pd.DataFrame:
    raw = pd.read_csv(data_url, parse_dates=["date"])
    required = {"date", "store", "item", "sales"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    electronics = raw[raw["item"].isin(ITEM_ALIASES)].copy()
    electronics["product"] = electronics["item"].map(ITEM_ALIASES)
    daily = (
        electronics.groupby(["date", "product"], as_index=False)["sales"]
        .sum()
        .rename(columns={"sales": "units"})
    )
    return daily


def next_diwali_window(target_year: int, radius_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    if target_year not in DIWALI_DATES:
        years = ", ".join(str(year) for year in sorted(DIWALI_DATES))
        raise ValueError(f"No Diwali date configured for {target_year}. Available: {years}")

    diwali = pd.Timestamp(DIWALI_DATES[target_year])
    return diwali - pd.Timedelta(days=radius_days), diwali + pd.Timedelta(days=radius_days)


def fit_and_forecast(series: pd.Series, forecast_end: pd.Timestamp) -> pd.DataFrame:
    series = series.asfreq("D").fillna(0)
    horizon = (forecast_end - series.index.max()).days
    if horizon <= 0:
        raise ValueError("Forecast end must be after the last training date.")

    transformed = np.log1p(series)
    model = SARIMAX(
        transformed,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    result = model.fit(disp=False)
    forecast = result.get_forecast(steps=horizon)
    frame = forecast.summary_frame(alpha=0.2)
    frame.index.name = "date"
    frame = frame.rename(
        columns={
            "mean": "predicted_units",
            "mean_ci_lower": "lower_80",
            "mean_ci_upper": "upper_80",
        }
    )
    frame[["predicted_units", "lower_80", "upper_80"]] = np.expm1(
        frame[["predicted_units", "lower_80", "upper_80"]]
    )
    return frame.reset_index()


def plot_forecast(
    history: pd.Series,
    forecast: pd.DataFrame,
    product: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    output_dir: Path,
) -> None:
    recent_history = history[history.index >= history.index.max() - pd.Timedelta(days=180)]

    plt.figure(figsize=(12, 5))
    plt.plot(recent_history.index, recent_history.values, label="Historical units")
    plt.plot(forecast["date"], forecast["predicted_units"], label="SARIMA forecast")
    plt.fill_between(
        forecast["date"],
        forecast["lower_80"],
        forecast["upper_80"],
        alpha=0.2,
        label="80% interval",
    )
    plt.axvspan(window_start, window_end, color="orange", alpha=0.15, label="Diwali window")
    plt.title(f"{product.replace('_', ' ')} daily demand forecast")
    plt.xlabel("Date")
    plt.ylabel("Units required")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"{product.lower()}_forecast.png", dpi=140)
    plt.close()


def run(config: ForecastConfig) -> pd.DataFrame:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    daily = load_daily_item_demand(config.data_url)
    window_start, window_end = next_diwali_window(
        config.target_year, config.diwali_window_days
    )

    all_windows = []
    for product in ITEM_ALIASES.values():
        product_frame = daily[daily["product"] == product].copy()
        history = product_frame.set_index("date")["units"].sort_index()
        forecast = fit_and_forecast(history, window_end)
        forecast["predicted_units"] = np.clip(forecast["predicted_units"], 0, None)
        forecast["lower_80"] = np.clip(forecast["lower_80"], 0, None)
        forecast["upper_80"] = np.clip(forecast["upper_80"], 0, None)
        forecast["product"] = product

        diwali_forecast = forecast[
            (forecast["date"] >= window_start) & (forecast["date"] <= window_end)
        ].copy()
        diwali_forecast["recommended_stock_units"] = np.ceil(
            diwali_forecast["upper_80"]
        ).astype(int)
        all_windows.append(diwali_forecast)

        plot_forecast(history, forecast, product, window_start, window_end, config.output_dir)

    result = pd.concat(all_windows, ignore_index=True)
    result = result[
        [
            "date",
            "product",
            "predicted_units",
            "lower_80",
            "upper_80",
            "recommended_stock_units",
        ]
    ]
    result.to_csv(config.output_dir / "diwali_electronics_requirements.csv", index=False)

    summary = (
        result.groupby("product", as_index=False)
        .agg(
            forecast_units=("predicted_units", "sum"),
            recommended_stock_units=("recommended_stock_units", "sum"),
            peak_daily_units=("recommended_stock_units", "max"),
        )
        .sort_values("recommended_stock_units", ascending=False)
    )
    summary.to_csv(config.output_dir / "diwali_electronics_summary.csv", index=False)
    return summary


def main() -> None:
    summary = run(parse_args())
    print("Diwali electronics requirement forecast")
    print(summary.to_string(index=False, formatters={"forecast_units": "{:.0f}".format}))


if __name__ == "__main__":
    main()
