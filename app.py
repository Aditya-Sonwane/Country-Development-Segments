import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import train
from src.model import FEATURES, METRICS_PATH, MODEL_PATH, MODEL_VERSION, distances, embed

st.set_page_config(page_title="Country Development Segments", page_icon="🌍", layout="centered")

st.markdown("""
<style>
.card{border-radius:14px;padding:1.5rem 1.8rem;margin:1.2rem 0 .6rem 0;color:#fff}
.card.under{background:linear-gradient(135deg,#991b1b,#f87171)}
.card.developing{background:linear-gradient(135deg,#b45309,#fbbf24)}
.card.developed{background:linear-gradient(135deg,#047857,#34d399)}
.card .big{font-size:2.2rem;font-weight:700;line-height:1.2}
.card .sub{opacity:.95}
.note{color:#667;font-size:.88rem}
</style>
""", unsafe_allow_html=True)

FIELDS = {
    "child_mort": ("Child mortality", "Deaths of children under 5 per 1,000 live births.", 0.5, "%.1f"),
    "exports": ("Exports (% of GDP)", "Goods and services exported, as a share of GDP.", 0.5, "%.1f"),
    "health": ("Health spending (% of GDP)", "Total health spending as a share of GDP.", 0.1, "%.1f"),
    "imports": ("Imports (% of GDP)", "Goods and services imported, as a share of GDP.", 0.5, "%.1f"),
    "income": ("Net income per person (US$)", "Average yearly income per person.", 100.0, "%.0f"),
    "inflation": ("Inflation (% per year)", "Annual growth of the general price level.", 0.1, "%.1f"),
    "life_expec": ("Life expectancy (years)", "Average years a newborn is expected to live.", 0.1, "%.1f"),
    "total_fer": ("Fertility rate", "Children per woman over her lifetime.", 0.05, "%.2f"),
    "gdpp": ("GDP per capita (US$)", "Economic output per person.", 100.0, "%.0f"),
}
ADVICE = {
    "Under-developed": ("under", "Priority for aid. Focus on child health, nutrition, basic services and "
                                  "access to clean water and schooling."),
    "Developing": ("developing", "Growing, with gaps to close. Invest in health systems, education and "
                                 "jobs, and keep inflation in check."),
    "Developed": ("developed", "Established economy. Support is better aimed at sustaining growth than at aid."),
}


def is_current():
    """True only if the saved model and metrics were produced by this version of the code."""
    try:
        return (MODEL_PATH.exists()
                and json.loads(METRICS_PATH.read_text()).get("version") == MODEL_VERSION)
    except (OSError, ValueError):
        return False


@st.cache_resource
def get_bundle():
    if not is_current():
        with st.spinner("Getting things ready for the first time (a few seconds)..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_info():
    return json.loads(METRICS_PATH.read_text())


bundle, info = get_bundle(), get_info()
model, names, countries, embedding = bundle["model"], bundle["names"], bundle["countries"], bundle["embedding"]
stats = info["feature_stats"]

st.title("🌍 Country Development Segments")
st.write("Enter a country's nine indicators to see whether it is under-developed, developing or developed.")

values = {}
with st.form("form"):
    cols = st.columns(3)
    for i, f in enumerate(FEATURES):
        label, hint, step, fmt = FIELDS[f]
        values[f] = cols[i % 3].number_input(
            label, min_value=0.0 if f != "inflation" else -50.0, max_value=float(stats[f]["max"]) * 2,
            value=float(stats[f]["median"]), step=step, format=fmt,
            help=f"{hint} Most countries are between {stats[f]['p01']:g} and {stats[f]['p99']:g}.")
    go = st.form_submit_button("Find segment", type="primary")

if go:
    out = [FIELDS[f][0].split(" (")[0].lower() for f in FEATURES if not stats[f]["min"] <= values[f] <= stats[f]["max"]]
    if out:
        st.warning("These values are outside the range of the countries the model has seen ("
                   + ", ".join(out) + "), so the result is less reliable.")
    frame = pd.DataFrame([values])
    d = distances(model, frame)[0]
    g = int(np.argmin(d))
    seg = names[g]
    css, advice = ADVICE[seg]
    st.markdown(f'<div class="card {css}"><div class="sub">This country is</div>'
                f'<div class="big">{seg}</div><div class="sub">{advice}</div></div>', unsafe_allow_html=True)

    prof = info["profiles"][seg]
    pct = int(np.searchsorted(info["distance_quantiles"][seg], d[g]))
    st.write(f"Closer to the centre of its group than {100 - min(pct, 100)}% of {prof['size']} countries in it."
             if pct < 100 else "Unusual for this group: it sits at the edge of the countries in it.")
    order = np.argsort(d)
    if d[order[0]] / d[order[1]] > 0.85:
        st.write(f"Close call: it also resembles the **{names[int(order[1])]}** group.")

    z = embed(model, frame)[0]
    near = np.argsort(np.linalg.norm(embedding - z, axis=1))[:3]
    st.write("Most similar countries: " + ", ".join(f"**{countries[i]}**" for i in near) + ".")

    table = pd.DataFrame({"Your country": {FIELDS[f][0]: values[f] for f in FEATURES},
                          f"Typical {seg.lower()} country": {FIELDS[f][0]: prof["mean"][f] for f in FEATURES}})
    st.dataframe(table.style.format("{:,.1f}"))
    st.markdown(f'<p class="note">Groups are found automatically from {info["rows"]} countries and '
                f'nine health, trade and income indicators; they describe similarity, not an official ranking.</p>',
                unsafe_allow_html=True)
