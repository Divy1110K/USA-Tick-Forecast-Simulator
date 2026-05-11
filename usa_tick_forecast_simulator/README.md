# USA Tick Spread Simulator (2027–2028)

This project builds a **USA-only simulator** for *Haemaphysalis longicornis* (Asian longhorned tick) using:

- GBIF occurrence records for the species
- a matched climate/environment dataset
- a state-level spread model for **2027** and **2028**

## What the simulator does

1. Filters the global GBIF file to **U.S. records only**
2. Aggregates tick activity by **state, year, and month**
3. Learns a **monthly climate suitability signal** from the matched climate file
4. Adds **neighbor spread pressure** between nearby Eastern / Mid-Atlantic / Midwest states
5. Fits a machine-learning model to historical state-month activity
6. Simulates likely activity for **2027** and **2028**

## Important limitation

This is a **research prototype / simulator**, not a definitive ecological forecast.

The climate file you provided is a matched subset and does **not** include true future climate projections for 2027–2028.  
So the simulator reuses the learned monthly climate pattern as a repeating climatology.

That means:

- good for **scenario exploration**
- good for a **PhD prototype / GitHub project**
- not yet a final publication-grade predictive model

## Files

- `usa_tick_simulator.py` — main script
- `outputs/usa_tick_monthly_forecast_2027_2028.csv`
- `outputs/usa_tick_annual_forecast_2027_2028.csv`
- `outputs/top_states_forecast_2027_2028.png`
- `outputs/forecast_heatmap_2027_2028.png`

## How to run

```bash
python usa_tick_simulator.py --tick-data "occurrence(7).txt" --climate-data "tick_climate_matched_records(1).csv" --output-dir outputs
```

## Suggested next upgrade

To make this stronger for research:

- add county-level modeling
- add real 2027–2028 climate projections
- include land cover and host species
- test Poisson / Negative Binomial and XGBoost models
- validate on a strict time split
