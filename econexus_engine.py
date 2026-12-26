"""EcoNexus combined engine: time + precision choice with a deadline guard.

Run (with internet, for Chennai weather):
  python econexus_engine.py --carbon IN-WE_2024_hourly.csv --price IN-WE_electricity_prices_2024.csv
Add --demo-weather to run offline (made-up weather, for testing only).

Assumption: jobs are known when the plan is made (batch / day-ahead planning).
"""
import argparse, io, json, urllib.request
import numpy as np
import pandas as pd

SLOT_H = 0.25          # 15-minute slots
DAY = 96
GPUS, POWER_KW = 2, 0.3
# Measured on Colab T4, batch 256: (runtime ratio, energy ratio)
PROFILES = {"fp32": (1.0, 1.0), "mixed": (10.2 / 13.3, 0.194 / 0.252)}
START, END = "2024-04-30", "2024-12-02"   # 1 extra day for the first forecast

def chennai_weather(demo):
    idx = pd.date_range(START, END + " 23:00", freq="h")
    if demo:
        h = idx.hour.values
        return pd.DataFrame({"temp": 29 + 4 * np.sin((h - 9) / 24 * 2 * np.pi),
                             "rh": 70 - 12 * np.sin((h - 9) / 24 * 2 * np.pi)}, index=idx)
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=13.08&longitude=80.27"
           f"&start_date={START}&end_date={END}"
           "&hourly=temperature_2m,relative_humidity_2m&timezone=Asia%2FKolkata")
    d = json.load(urllib.request.urlopen(url, timeout=60))["hourly"]
    return pd.DataFrame({"temp": d["temperature_2m"], "rh": d["relative_humidity_2m"]},
                        index=pd.to_datetime(d["time"]))

def local_series(path, column):
    df = pd.read_csv(path)
    t = pd.to_datetime(df["Datetime (UTC)"], utc=True).dt.tz_convert("Asia/Kolkata")
    s = pd.Series(df[column].values, index=t.dt.tz_localize(None).dt.floor("h"))
    return s[~s.index.duplicated()]

def water_per_kwh(temp, rh):
    wb = (temp * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(temp + rh)
          - np.arctan(rh - 1.676331) + 0.00391838 * rh**1.5 * np.arctan(0.023101 * rh)
          - 4.686035)                                   # Stull (2011)
    return np.clip(0.2 + 0.07 * (wb - 10), 0.2, 1.8)    # our assumed formula

def load_signals(carbon_csv, price_csv, demo):
    w = chennai_weather(demo)
    df = pd.DataFrame(index=w.index)
    df["carbon"] = local_series(carbon_csv, "Carbon Intensity gCO₂eq/kWh (direct)") / 1000  # kg/kWh
    df["cost"] = local_series(price_csv, "Price (USD/MWh)") / 1000                          # USD/kWh
    df["water"] = water_per_kwh(w.temp, w.rh)                                               # L/kWh
    df = df.interpolate(limit_direction="both")
    return {k: np.repeat(df[k].values, 4) for k in ("carbon", "cost", "water")}

def make_jobs(n, n_slots, seed):
    rng = np.random.default_rng(seed)
    jobs = []
    for i, arrive in enumerate(sorted(rng.integers(DAY, n_slots - 3 * DAY, n))):
        run = int(rng.integers(1, 7)) * 4
        urgent = bool(rng.random() < 0.3)
        deadline = int(arrive) + (run + 8 if urgent else DAY)
        jobs.append(dict(id=i, arrive=int(arrive), run=run, urgent=urgent, deadline=deadline))
    return jobs

def length(job, profile):
    return int(np.ceil(job["run"] * PROFILES[profile][0]))

def footprint(job, start, profile, sig):
    """carbon, cost, water for one job. Energy uses measured ratio, not rounded slots."""
    time_r, energy_r = PROFILES[profile]
    exact = job["run"] * time_r
    frac = np.ones(length(job, profile))
    frac[-1] = exact - (len(frac) - 1)
    kwh = POWER_KW * (energy_r / time_r) * SLOT_H * frac
    s = slice(start, start + len(frac))
    return np.array([kwh @ sig["carbon"][s], kwh @ sig["cost"][s],
                     kwh @ sig["water"][s]]), kwh.sum()

def fifo(jobs, n_slots):
    busy = np.zeros((GPUS, n_slots + 100 * DAY), bool)
    plan = {}
    for j in sorted(jobs, key=lambda j: (j["arrive"], not j["urgent"], j["id"])):
        t, L = j["arrive"], j["run"]
        while True:
            g = next((g for g in range(GPUS) if not busy[g, t:t + L].any()), None)
            if g is not None:
                break
            t += 1
        busy[g, t:t + L] = True
        plan[j["id"]] = (g, t, "fp32")
    return plan, busy

def optimise(jobs, sig, profiles, shift, weights, no_worse, n_slots):
    """Deadline guard: start from FIFO and move ONE job at a time into free slots.
    Other jobs never move, and the moved job must finish by its deadline
    (or no later than FIFO, if FIFO already missed it)."""
    plan, busy = fifo(jobs, n_slots)
    fc = {k: np.concatenate([v[:DAY], v[:-DAY]]) for k, v in sig.items()}  # yesterday
    for j in sorted(jobs, key=lambda j: (j["arrive"], j["id"])):
        g0, t0, p0 = plan[j["id"]]
        L0 = length(j, p0)
        limit = max(j["deadline"], t0 + L0)
        base = footprint(j, t0, p0, fc)[0]
        best, best_score = (g0, t0, p0), float(np.dot(weights, np.ones(3)))
        busy[g0, t0:t0 + L0] = False
        for p in profiles:
            L = length(j, p)
            last = min(limit - L, n_slots - L)
            starts = range(j["arrive"], last + 1) if shift else [t0]
            for t in starts:
                value = None
                for g in range(GPUS):
                    if busy[g, t:t + L].any():
                        continue
                    if value is None:
                        value = footprint(j, t, p, fc)[0] / base
                    if no_worse and (value > 1 + 1e-9).any():
                        continue
                    score = float(np.dot(weights, value))
                    if score < best_score - 1e-9:
                        best, best_score = (g, t, p), score
        g, t, p = best
        busy[g, t:t + length(j, p)] = True
        plan[j["id"]] = best
    return plan

def evaluate(jobs, plan, sig):
    total, kwh, late, delay = np.zeros(3), 0.0, set(), 0.0
    used = np.zeros((GPUS, len(sig["carbon"]) + 100 * DAY), int)
    for j in jobs:
        g, t, p = plan[j["id"]]
        L = length(j, p)
        used[g, t:t + L] += 1
        v, e = footprint(j, t, p, sig)        # scored on ACTUAL values
        total += v
        kwh += e
        delay += (t - j["arrive"]) * SLOT_H
        if t + L > j["deadline"]:
            late.add(j["id"])
    assert used.max() <= 1, "two jobs on one GPU"
    return dict(kWh=kwh, CO2=total[0], cost=total[1], water=total[2],
                late=late, delay_h=delay / len(jobs))

BALANCED = (0.5, 0.25, 0.25)
POLICIES = {   # name: (profiles, may shift time, weights, no-worse rule)
    "FIFO": None,
    "Carbon-only": (["fp32"], True, (1, 0, 0), False),
    "Scheduling only": (["fp32"], True, BALANCED, True),
    "Tuning only": (["mixed"], False, BALANCED, True),
    "EcoNexus combined": (["fp32", "mixed"], True, BALANCED, True),
}

def benchmark(sig, n_jobs=1200, seeds=range(5)):
    n = len(sig["carbon"])
    rows = []
    for seed in seeds:
        jobs = make_jobs(n_jobs, n, seed)
        base = None
        for name, cfg in POLICIES.items():
            plan = fifo(jobs, n)[0] if cfg is None else optimise(jobs, sig, *cfg, n)
            r = evaluate(jobs, plan, sig)
            base = base or r
            new_late = len(r["late"] - base["late"])
            assert new_late == 0, f"guard failed: {name}"
            rows.append(dict(policy=name, seed=seed,
                             **{f"{k}_%": 100 * (r[k] / base[k] - 1)
                                for k in ("kWh", "CO2", "cost", "water")},
                             late=len(r["late"]), new_late=new_late, delay_h=r["delay_h"]))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--carbon", required=True)
    ap.add_argument("--price", required=True)
    ap.add_argument("--demo-weather", action="store_true")
    ap.add_argument("--jobs", type=int, default=1200)
    a = ap.parse_args()
    out = benchmark(load_signals(a.carbon, a.price, a.demo_weather), a.jobs)
    out.to_csv("ablation_runs.csv", index=False)
    print(out.groupby("policy", sort=False).mean().drop(columns="seed").round(2).to_string())
