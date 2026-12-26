from pathlib import Path
import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import econexus_engine as eng

ROOT = Path(__file__).resolve().parent.parent
CARBON = ROOT / "data/carbon_intensity/IN-WE/2024/IN-WE_2024_hourly.csv"
PRICE = ROOT / "data/electricity_prices/standardized/IN-WE/2024/IN-WE_electricity_prices_2024.csv"

@st.cache_data
def signals():
    cache = ROOT / "signals.csv"
    if not cache.exists():
        pd.DataFrame(eng.load_signals(CARBON, PRICE, False)).to_csv(cache, index=False)
    return {k: v.to_numpy() for k, v in pd.read_csv(cache).items()}

st.title("EcoNexus combined engine")
st.caption("Simulated schedules. Energy ratios measured on a Colab T4. "
           "Chennai weather; Western India carbon and price as a proxy.")

runs = ROOT / "ablation_runs.csv"
if runs.exists():
    st.subheader("Change vs FIFO (average of 5 runs)")
    table = pd.read_csv(runs).groupby("policy", sort=False).mean().drop(columns="seed")
    st.dataframe(table.round(2))
else:
    st.warning("ablation_runs.csv not found. Run econexus_engine.py first.")

st.subheader("Why this choice?")
st.caption("One job on a free GPU (no queue). Decisions use yesterday's values as the forecast.")
day = st.date_input("Arrival date", dt.date(2024, 5, 14),
                    min_value=dt.date(2024, 5, 1), max_value=dt.date(2024, 11, 30))
hour = st.slider("Arrival hour", 0, 23, 9)
run_h = st.slider("Run time at full precision (hours)", 1, 6, 2)
wait_h = st.slider("Deadline (hours after arrival)", run_h, 24, max(10, run_h))
w = np.array([st.slider(f"{n} weight", 0.0, 1.0, v) for n, v in
              (("Carbon", 0.5), ("Cost", 0.25), ("Water", 0.25))])
if w.sum() == 0:
    st.stop()
w = w / w.sum()

sig = signals()
fc = {k: np.concatenate([v[:eng.DAY], v[:-eng.DAY]]) for k, v in sig.items()}
arrive = ((day - dt.date.fromisoformat(eng.START)).days * 24 + hour) * 4
job = dict(run=run_h * 4)
base = eng.footprint(job, arrive, "fp32", fc)[0]

best, best_score, rejected, checked = (arrive, "fp32"), 1.0, 0, 0
for p in eng.PROFILES:
    for t in range(arrive, arrive + wait_h * 4 - eng.length(job, p) + 1):
        ratio = eng.footprint(job, t, p, fc)[0] / base
        checked += 1
        if (ratio > 1 + 1e-9).any():
            rejected += 1
        elif w @ ratio < best_score - 1e-9:
            best, best_score = (t, p), w @ ratio

t, p = best
start = dt.datetime.combine(day, dt.time(hour)) + dt.timedelta(minutes=15 * (t - arrive))
precision = "mixed precision" if p == "mixed" else "full precision"
st.success(f"Start {start:%d %b, %H:%M} with {precision}")
forecast = eng.footprint(job, t, p, fc)[0] / base
actual = eng.footprint(job, t, p, sig)[0] / eng.footprint(job, arrive, "fp32", sig)[0]
st.table(pd.DataFrame({"Forecast change %": (forecast - 1) * 100,
                       "Actual change %": (actual - 1) * 100},
                      index=["CO2", "Cost", "Water"]).round(1))
st.write(f"Compared with starting now at full precision. Checked {checked} options that "
         f"meet the deadline; rejected {rejected} because CO2, cost or water was "
         "forecast to be worse.")
