
from __future__ import annotations
import argparse
from pathlib import Path
import math
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

EASTERN_STATE_GRAPH = {
    "Arkansas": ["Missouri", "Tennessee"],
    "Connecticut": ["New York", "Massachusetts", "Rhode Island"],
    "Delaware": ["Maryland", "New Jersey", "Pennsylvania"],
    "District of Columbia": ["Maryland", "Virginia"],
    "Illinois": ["Indiana", "Missouri", "Wisconsin"],
    "Indiana": ["Illinois", "Michigan", "Ohio", "Kentucky"],
    "Kentucky": ["Indiana", "Ohio", "West Virginia", "Virginia", "Tennessee", "Missouri"],
    "Maine": ["New Hampshire"],
    "Maryland": ["Virginia", "West Virginia", "Pennsylvania", "Delaware", "District of Columbia"],
    "Massachusetts": ["New York", "Vermont", "New Hampshire", "Connecticut", "Rhode Island"],
    "Michigan": ["Ohio", "Indiana", "Wisconsin"],
    "Missouri": ["Arkansas", "Tennessee", "Kentucky", "Illinois"],
    "New Hampshire": ["Maine", "Vermont", "Massachusetts"],
    "New Jersey": ["New York", "Pennsylvania", "Delaware"],
    "New York": ["Pennsylvania", "New Jersey", "Connecticut", "Massachusetts", "Vermont"],
    "North Carolina": ["Virginia", "Tennessee"],
    "Ohio": ["Michigan", "Pennsylvania", "West Virginia", "Kentucky", "Indiana"],
    "Pennsylvania": ["New York", "New Jersey", "Delaware", "Maryland", "West Virginia", "Ohio"],
    "Rhode Island": ["Connecticut", "Massachusetts"],
    "Tennessee": ["Arkansas", "Missouri", "Kentucky", "Virginia", "North Carolina"],
    "Vermont": ["New York", "New Hampshire", "Massachusetts"],
    "Virginia": ["Maryland", "District of Columbia", "West Virginia", "Kentucky", "Tennessee", "North Carolina"],
    "West Virginia": ["Ohio", "Pennsylvania", "Maryland", "Virginia", "Kentucky"],
    "Wisconsin": ["Michigan", "Illinois"],
}

FORECAST_STATES = sorted(EASTERN_STATE_GRAPH.keys())

def load_tick_data(path: str | Path) -> pd.DataFrame:
    usecols = [
        "gbifID", "countryCode", "stateProvince", "year", "month", "eventDate",
        "decimalLatitude", "decimalLongitude", "basisOfRecord"
    ]
    df = pd.read_csv(path, sep="\t", low_memory=False, usecols=usecols)
    df = df[df["countryCode"] == "US"].copy()
    df["stateProvince"] = df["stateProvince"].astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["month"] = pd.to_numeric(df["month"], errors="coerce")
    df = df[df["stateProvince"].isin(FORECAST_STATES)]
    df = df[df["year"].between(2018, 2026, inclusive="both") & df["month"].between(1, 12, inclusive="both")]
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    return df

def load_climate_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = ["month", "t2m_C", "d2m_C", "swvl1", "lai_hv", "lai_lv"]
    df = df[cols].copy()
    df["month"] = pd.to_numeric(df["month"], errors="coerce").astype(int)
    monthly = df.groupby("month", as_index=False).mean()
    # fill missing months using linear interpolation, then edge-fill
    monthly = monthly.set_index("month").reindex(range(1, 13))
    monthly = monthly.interpolate(limit_direction="both")
    monthly = monthly.ffill().bfill().reset_index().rename(columns={"index": "month"})
    return monthly

def build_month_suitability(tick_df: pd.DataFrame, climate_monthly: pd.DataFrame) -> pd.DataFrame:
    month_counts = tick_df.groupby("month").size().reindex(range(1, 13), fill_value=0)
    max_count = max(month_counts.max(), 1)
    seasonal = (month_counts / max_count).rename("seasonal_strength")

    # climate normalization learned from observed climate range; not a future climate projection
    c = climate_monthly.copy()
    for col in ["t2m_C", "d2m_C", "swvl1", "lai_hv", "lai_lv"]:
        mn, mx = float(c[col].min()), float(c[col].max())
        if mx - mn < 1e-9:
            c[col + "_norm"] = 0.5
        else:
            c[col + "_norm"] = (c[col] - mn) / (mx - mn)

    # Conditions from matched data suggest moderate temp/dewpoint and lower soil moisture are favorable.
    c["climate_score"] = (
        0.30 * (1 - (c["t2m_C_norm"] - 0.55).abs()) +
        0.20 * (1 - (c["d2m_C_norm"] - 0.60).abs()) +
        0.20 * (1 - c["swvl1_norm"]) +
        0.20 * (1 - (c["lai_hv_norm"] - 0.70).abs()) +
        0.10 * (1 - c["lai_lv_norm"])
    ).clip(lower=0.0)
    out = c[["month", "climate_score"]].copy()
    out["seasonal_strength"] = out["month"].map(seasonal).fillna(0)
    out["month_suitability"] = 0.6 * out["seasonal_strength"] + 0.4 * out["climate_score"]
    return out

def make_panel(tick_df: pd.DataFrame) -> pd.DataFrame:
    counts = tick_df.groupby(["stateProvince", "year", "month"]).size().reset_index(name="count")
    idx = pd.MultiIndex.from_product(
        [FORECAST_STATES, range(2018, 2027), range(1, 13)],
        names=["stateProvince", "year", "month"],
    )
    panel = counts.set_index(["stateProvince", "year", "month"]).reindex(idx, fill_value=0).reset_index()
    return panel

def add_neighbor_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    state_year_month_to_count = {(r.stateProvince, r.year, r.month): r.count for r in df.itertuples()}
    records = []
    for row in df.itertuples(index=False):
        neighbors = EASTERN_STATE_GRAPH.get(row.stateProvince, [])
        neigh_same_month_prev_year = sum(state_year_month_to_count.get((n, row.year - 1, row.month), 0) for n in neighbors)
        neigh_recent = 0
        for n in neighbors:
            for m in range(1, 13):
                neigh_recent += state_year_month_to_count.get((n, row.year - 1, m), 0)
        records.append((neigh_same_month_prev_year, neigh_recent))
    df[["neighbor_prev_same_month", "neighbor_prev_year_total"]] = pd.DataFrame(records, index=df.index)
    return df

def engineer_features(panel: pd.DataFrame, month_suitability: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["stateProvince", "year", "month"]).copy()
    df["prev_same_month"] = df.groupby(["stateProvince", "month"])["count"].shift(1).fillna(0)
    df["prev_two_year_same_month_avg"] = (
        df.groupby(["stateProvince", "month"])["count"].transform(lambda s: s.shift(1).rolling(2, min_periods=1).mean())
    ).fillna(0)
    yearly = df.groupby(["stateProvince", "year"])["count"].sum().rename("year_total").reset_index()
    df = df.merge(yearly, on=["stateProvince", "year"], how="left")
    yearly_prev = yearly.rename(columns={"year": "year_for_merge", "year_total": "prev_year_total"})
    yearly_prev["year"] = yearly_prev["year_for_merge"] + 1
    df = df.merge(yearly_prev[["stateProvince", "year", "prev_year_total"]], on=["stateProvince", "year"], how="left")
    df["prev_year_total"] = df["prev_year_total"].fillna(0)
    year_totals = yearly.sort_values(["stateProvince", "year"])
    trend = year_totals.copy()
    trend["trend"] = trend.groupby("stateProvince")["year_total"].diff().fillna(0)
    df = df.merge(trend[["stateProvince", "year", "trend"]], on=["stateProvince", "year"], how="left")
    df["trend"] = df["trend"].fillna(0)
    df = add_neighbor_features(df)
    df = df.merge(month_suitability, on="month", how="left")
    df["is_peak_season"] = df["month"].between(4, 7).astype(int)
    df["state_active_before"] = (df["prev_year_total"] > 0).astype(int)
    return df

def fit_model(train_df: pd.DataFrame):
    feature_cols = [
        "month", "prev_same_month", "prev_two_year_same_month_avg", "prev_year_total", "trend",
        "neighbor_prev_same_month", "neighbor_prev_year_total",
        "month_suitability", "seasonal_strength", "climate_score",
        "is_peak_season", "state_active_before"
    ]
    X = train_df[feature_cols]
    y = np.log1p(train_df["count"])
    model = RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)
    return model, feature_cols


def forecast_future(panel_feat: pd.DataFrame, model, feature_cols: list[str], month_suitability: pd.DataFrame) -> pd.DataFrame:
    history = panel_feat.copy()
    forecasts = []
    month_map = month_suitability.set_index("month").to_dict("index")

    def get_count_table(year: int) -> dict[tuple[str, int], float]:
        sub = history[history["year"] == year][["stateProvince", "month", "count"]]
        return {(r.stateProvince, int(r.month)): float(r.count) for r in sub.itertuples(index=False)}

    def get_year_totals(year: int) -> dict[str, float]:
        return history[history["year"] == year].groupby("stateProvince")["count"].sum().to_dict()

    for year in [2027, 2028]:
        prev_counts = get_count_table(year - 1)
        prev2_counts = get_count_table(year - 2)
        prev_totals = get_year_totals(year - 1)
        prev_prev_totals = get_year_totals(year - 2)

        rows = []
        for state in FORECAST_STATES:
            state_active_before = 1 if prev_totals.get(state, 0) > 0 else 0
            trend = prev_totals.get(state, 0) - prev_prev_totals.get(state, 0)
            neighbors = EASTERN_STATE_GRAPH.get(state, [])
            neighbor_prev_year_total = sum(prev_totals.get(n, 0) for n in neighbors)
            for month in range(1, 13):
                ms = month_map[month]
                prev_same_month = prev_counts.get((state, month), 0.0)
                prev_two_year_same_month_avg = np.mean([prev_counts.get((state, month), 0.0), prev2_counts.get((state, month), 0.0)])
                neighbor_prev_same_month = sum(prev_counts.get((n, month), 0.0) for n in neighbors)
                rows.append({
                    "stateProvince": state,
                    "year": year,
                    "month": month,
                    "prev_same_month": prev_same_month,
                    "prev_two_year_same_month_avg": prev_two_year_same_month_avg,
                    "prev_year_total": prev_totals.get(state, 0.0),
                    "trend": trend,
                    "neighbor_prev_same_month": neighbor_prev_same_month,
                    "neighbor_prev_year_total": neighbor_prev_year_total,
                    "month_suitability": ms["month_suitability"],
                    "seasonal_strength": ms["seasonal_strength"],
                    "climate_score": ms["climate_score"],
                    "is_peak_season": 1 if 4 <= month <= 7 else 0,
                    "state_active_before": state_active_before,
                })

        year_df = pd.DataFrame(rows)
        preds = np.expm1(model.predict(year_df[feature_cols]))
        invasion_boost = np.where(
            (year_df["state_active_before"].to_numpy() == 0) & (year_df["neighbor_prev_year_total"].to_numpy() > 0),
            0.10 * np.log1p(year_df["neighbor_prev_year_total"].to_numpy()) * year_df["month_suitability"].to_numpy(),
            0.0,
        )
        year_df["predicted_count"] = np.clip(preds + invasion_boost, 0.0, 75.0)
        year_df["count"] = year_df["predicted_count"]
        year_df["year_total"] = year_df.groupby("stateProvince")["count"].transform("sum")
        cols_for_history = [c for c in history.columns if c in year_df.columns]
        history = pd.concat([history, year_df[cols_for_history]], ignore_index=True, sort=False)
        forecasts.append(year_df)

    fc = pd.concat(forecasts, ignore_index=True)
    fc["rounded_count"] = np.round(fc["predicted_count"], 2)
    return fc

def save_outputs(forecast_df: pd.DataFrame, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    forecast_df.to_csv(outdir / "usa_tick_monthly_forecast_2027_2028.csv", index=False)

    annual = forecast_df.groupby(["year", "stateProvince"], as_index=False)["predicted_count"].sum()
    annual["predicted_count"] = annual["predicted_count"].round(2)
    annual.to_csv(outdir / "usa_tick_annual_forecast_2027_2028.csv", index=False)

    top = annual.sort_values(["year", "predicted_count"], ascending=[True, False]).groupby("year").head(10)
    plt.figure(figsize=(10, 6))
    for yr in sorted(top["year"].unique()):
        sub = top[top["year"] == yr].sort_values("predicted_count", ascending=True)
        plt.barh([f"{s} ({yr})" for s in sub["stateProvince"]], sub["predicted_count"])
    plt.xlabel("Predicted annual tick activity score / expected count")
    plt.ylabel("State")
    plt.title("Top predicted U.S. states for Haemaphysalis longicornis activity")
    plt.tight_layout()
    plt.savefig(outdir / "top_states_forecast_2027_2028.png", dpi=180)
    plt.close()

    pivot = annual.pivot(index="stateProvince", columns="year", values="predicted_count").fillna(0)
    pivot = pivot.sort_values([2028, 2027], ascending=False)
    plt.figure(figsize=(8, max(6, len(pivot) * 0.28)))
    plt.imshow(pivot.values, aspect="auto")
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.colorbar(label="Predicted activity")
    plt.title("2027–2028 predicted tick activity by state")
    plt.tight_layout()
    plt.savefig(outdir / "forecast_heatmap_2027_2028.png", dpi=180)
    plt.close()

    summary = {
        "model_note": (
            "This simulator uses USA GBIF tick records for Haemaphysalis longicornis plus monthly climate suitability "
            "learned from the matched climate subset. Because no 2027-2028 climate projection file was supplied, "
            "the simulator reuses learned monthly seasonal/climate suitability as a repeating climatology."
        ),
        "forecast_years": [2027, 2028],
        "states_modeled": FORECAST_STATES,
    }
    (outdir / "model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description="USA tick spread simulator for 2027-2028.")
    parser.add_argument("--tick-data", default="occurrence.txt", help="Path to GBIF occurrence TSV.")
    parser.add_argument("--climate-data", default="tick_climate_matched_records.csv", help="Path to matched climate CSV.")
    parser.add_argument("--output-dir", default="outputs", help="Directory to write forecast files.")
    args = parser.parse_args()

    tick_df = load_tick_data(args.tick_data)
    climate_monthly = load_climate_data(args.climate_data)
    month_suitability = build_month_suitability(tick_df, climate_monthly)
    panel = make_panel(tick_df)
    feat = engineer_features(panel, month_suitability)
    train = feat[feat["year"] <= 2026].copy()
    model, feature_cols = fit_model(train)
    forecast = forecast_future(feat, model, feature_cols, month_suitability)
    save_outputs(forecast, Path(args.output_dir))

    annual = forecast.groupby(["year", "stateProvince"], as_index=False)["predicted_count"].sum()
    annual = annual.sort_values(["year", "predicted_count"], ascending=[True, False])
    print("\nTop predicted states:")
    for yr in [2027, 2028]:
        print(f"\n{yr}")
        print(annual[annual["year"] == yr].head(10).to_string(index=False))

if __name__ == "__main__":
    main()
