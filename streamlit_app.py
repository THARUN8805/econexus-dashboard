import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="EcoNexus AI", layout="wide")

INK, TEAL, GOOD, BAD = "#12302F", "#0F3B3A", "#1F7A4D", "#B4532A"
COLOURS = ["#9AAFAD", "#4C8FBF", "#8CC7A1", "#E0A458", "#0F6B5C"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Source+Sans+3:wght@400;600&display=swap');
html, body, .stApp, p, td, th {font-family:'Source Sans 3',sans-serif;}
h1, h2, h3, .big {font-family:'Space Grotesk',sans-serif !important;}
.stApp {background:#F4F8F6; color:#12302F;}
.hero {background:#0F3B3A; border-radius:18px; padding:30px 36px; margin-bottom:18px;}
.hero h1 {color:#fff; margin:0; padding:0; font-size:2.6rem;}
.hero p {color:#CFE5DD; margin:8px 0 0; font-size:1.15rem;}
.ledger {width:100%; border-collapse:collapse; background:#fff; border-radius:12px; overflow:hidden;}
.ledger th, .ledger td {padding:14px 18px; text-align:right; border:0; border-bottom:1px solid #E1EBE7;}
.ledger th:first-child, .ledger td:first-child {text-align:left;}
.ledger tr.ours {background:#E5F3EC; font-weight:600;}
.good {color:#1F7A4D;} .bad {color:#B4532A;} .big {font-size:1.35rem;}
</style>
<div class="hero">
  <h1>EcoNexus AI</h1>
  <p>Where and when should an AI job run, once carbon, cost, water, energy and deadlines all count?</p>
</div>
""", unsafe_allow_html=True)


def show(fig):
    fig.update_layout(template="plotly_white", font_color=INK, colorway=COLOURS,
                      legend_title_text="", margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, theme=None)


def cell(value):
    if abs(value) < 0.05:
        return "<td>no change</td>"
    css, word = ("good", "lower") if value < 0 else ("bad", "higher")
    return f"<td class='{css} big'>{abs(value):.1f}% {word}</td>"


combined, sites, single, energy, signals = st.tabs(
    ["Combined test", "Five data centres", "Single site", "GPU energy", "Grid and weather"])

with combined:
    st.subheader("Scheduling and GPU tuning on 20 real training jobs")
    st.caption("Energy and accuracy measured on a Tesla T4. Start times simulated. "
               "Carbon, water and cost estimated. GPU queues are not modelled.")
    c = pd.read_csv("combined_results.csv")
    keys = {"energy_wh": "Energy", "co2_g": "CO2", "water_ml": "Water", "cost_microusd": "Cost"}
    total = c.groupby("policy")[list(keys)].sum()
    saved = 100 * (total / total.loc["1 baseline"] - 1)
    for col, (key, label) in zip(st.columns(4), keys.items()):
        col.metric(label, f"{saved.loc['4 combined', key]:+.1f}%")
    long = saved.drop(index="1 baseline").rename(columns=keys)
    long.index = [name[2:].capitalize() for name in long.index]
    long = long.reset_index().melt(id_vars="index")
    show(px.bar(long, x="variable", y="value", color="index", barmode="group",
                title="Change from baseline (below zero is better)",
                labels={"variable": "", "value": "% change"}))
    extra = c.groupby("policy")[["accuracy", "delay_h"]].mean()
    st.write(f"Accuracy: {extra.loc['1 baseline', 'accuracy']:.2f}% at baseline and "
             f"{extra.loc['4 combined', 'accuracy']:.2f}% combined. "
             f"Average delay: {extra.loc['4 combined', 'delay_h']:.1f} hours.")

with sites:
    st.subheader("Trade-offs against running every job at its home site")
    st.caption("Simulated in SustainCluster: 7 days, 5 runs")
    raw = pd.read_csv("sustaincluster_results.csv")
    guard = pd.read_csv("guard_results.csv")
    raw = pd.concat([raw, guard[guard["policy"] == "econexus_guard"]])
    mean = raw.drop(columns="seed").groupby("policy").mean()
    change = 100 * (mean / mean.loc["local_fifo"] - 1)
    names = {"carbon_delay": "Carbon only, delay", "econexus_delay": "EcoNexus, delay",
             "carbon_move": "Carbon only, choose site", "econexus_move": "EcoNexus, choose site",
             "econexus_guard": "EcoNexus, choose site + guard"}
    keys = {"co2_kg": "CO2", "cost_usd": "Cost", "water_l": "Water",
            "energy_kwh": "Energy", "sla_violated": "Missed deadlines"}
    rows = "".join(
        f"<tr class='{'ours' if p == 'econexus_guard' else ''}'><td>{label}</td>"
        + "".join(cell(change.loc[p, k]) for k in keys) + "</tr>"
        for p, label in names.items())
    head = "".join(f"<th>{label}</th>" for label in keys.values())
    st.markdown(f"<table class='ledger'><tr><th>Policy</th>{head}</tr>{rows}</table>",
                unsafe_allow_html=True)
    long = change.loc[list(names), ["co2_kg", "cost_usd", "water_l", "energy_kwh"]]
    long = long.rename(index=names, columns=keys).reset_index().melt(id_vars="policy")
    show(px.bar(long, x="variable", y="value", color="policy", barmode="group",
                title="Change from home site (below zero is better)",
                labels={"variable": "", "value": "% change"}))

with single:
    st.subheader("EcoNexus against FIFO with urgent jobs first")
    st.caption("Simulated: Mumbai 2024 data, 10 random workloads. Water uses an assumed formula.")
    r = pd.read_csv("robustness_results.csv")
    cols = st.columns(5)
    for col, (label, key, unit) in zip(cols, [
            ("Cost", "cost_usd_change_%", "%"), ("CO2", "co2_kg_change_%", "%"),
            ("Water", "water_l_change_%", "%"),
            ("Extra late urgent jobs", "extra_missed_urgent", ""),
            ("Extra late flexible jobs", "extra_missed_flex", "")]):
        col.metric(label, f"{r[key].mean():+.2f}{unit}")
    st.dataframe(pd.read_csv("scheduler_results_v3.csv"), hide_index=True)

with energy:
    st.subheader("Batch size and precision on a Tesla T4")
    st.caption("Measured GPU energy, 3 runs per setting. CPU and cooling not included.")
    e = pd.read_csv("energy_measurements.csv")
    m = e.groupby(["batch", "precision"], as_index=False)[["energy_wh", "accuracy"]].mean()
    m["batch"] = m["batch"].astype(str)
    left, right = st.columns(2)
    for col, key, title in [(left, "energy_wh", "Energy (Wh)"), (right, "accuracy", "Accuracy (%)")]:
        with col:
            fig = px.bar(m, x="batch", y=key, color="precision", barmode="group", title=title)
            fig.update_xaxes(type="category")
            show(fig)
    st.subheader("Scheduling and tuning together")
    st.caption("Estimated: applies the batch 256 saving to every job in the single-site study.")
    st.dataframe(pd.read_csv("ablation_results.csv"), hide_index=True)

with signals:
    st.subheader("An average day in Western India, 2024")
    st.caption("Carbon values are estimates, water is from an assumed formula, weather is historical.")
    d = pd.read_csv("hourly_average.csv")
    options = {"Carbon (g/kWh)": "carbon_g_kwh", "Price (USD/MWh)": "price_usd_mwh",
               "Water (L/kWh)": "water_l_kwh"}
    choice = st.radio("Show", list(options), horizontal=True)
    show(px.area(d, x="hour", y=options[choice],
                 labels={"hour": "Hour of day (IST)", options[choice]: choice}))
    st.caption("The vertical axis starts at zero, so small differences look small.")
