"""Bedside view of the sepsis early-warning model on unseen hospital-B patients.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sepsis.data import LABEL_SHIFT_HOURS  # noqa: E402
from sepsis.features import build_features  # noqa: E402
from sepsis.metrics import alert_events  # noqa: E402

st.set_page_config(page_title="Sepsis Early Warning", page_icon="🩺", layout="wide")

NAMES = {
    "HR": "Heart rate", "O2Sat": "SpO2", "Temp": "Temperature", "SBP": "Systolic BP",
    "MAP": "Mean arterial pressure", "DBP": "Diastolic BP", "Resp": "Respiratory rate",
    "EtCO2": "End-tidal CO2", "ICULOS": "Hours in ICU", "HospAdmTime": "Hours since hospital admission",
    "BUN": "Urea (BUN)", "WBC": "White cells", "Hct": "Haematocrit", "Hgb": "Haemoglobin",
    "FiO2": "Oxygen given (FiO2)", "PTT": "Clotting time (PTT)",
}
SUFFIX = {
    "_last": "latest", "_hrs_since": "hours since last measured", "_n_tests": "number of tests so far",
    "_mean6h": "mean, last 6h", "_min6h": "min, last 6h", "_max6h": "max, last 6h",
    "_std6h": "variability, last 6h", "_delta6h": "change over 6h", "_from_first": "change since admission",
}
SPECIAL = {
    "shock_index": "Shock index (HR / SBP)", "bun_creatinine": "BUN / creatinine ratio",
    "pulse_pressure": "Pulse pressure", "sirs": "SIRS criteria met",
    "qsofa_partial": "qSOFA (2 items)", "labs_ordered_last24h": "Hours with lab tests, last 24h",
}


def pretty(feature: str) -> str:
    if feature in SPECIAL:
        return SPECIAL[feature]
    for suf, text in SUFFIX.items():
        if feature.endswith(suf):
            base = feature[: -len(suf)]
            return f"{NAMES.get(base, base)} ({text})"
    return NAMES.get(feature, feature)


@st.cache_resource
def load_model():
    booster = lgb.Booster(model_file=str(ROOT / "models" / "lgb.txt"))
    meta = json.loads((ROOT / "models" / "meta.json").read_text())
    return booster, meta


@st.cache_data
def load_demo() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "demo_patients.parquet")


@st.cache_data
def load_results() -> dict:
    return json.loads((ROOT / "reports" / "results.json").read_text())


booster, meta = load_model()
demo = load_demo()

st.title("🩺 Sepsis Early Warning")
st.caption(
    "Hourly sepsis risk for ICU patients from **hospital B**, a hospital the model never saw "
    "during training (PhysioNet 2019 data). Research demo — not a medical device."
)

tab_patient, tab_results = st.tabs(["Patient timeline", "How well does it work?"])

with tab_patient:
    pats = (demo.groupby("patient_id")
            .agg(septic=("SepsisLabel", "max"), hours=("hour", "size"))
            .reset_index())
    pats["label"] = pats.apply(
        lambda r: f"{r.patient_id} · {'developed sepsis' if r.septic else 'no sepsis'} · {r.hours} h", axis=1)

    c1, c2, c3 = st.columns([2, 1, 1])
    group = c2.radio("Show", ["All", "Developed sepsis", "No sepsis"], horizontal=False)
    if group != "All":
        pats = pats[pats.septic == (group == "Developed sepsis")]
    choice = c1.selectbox("Patient", pats["label"].tolist())
    threshold = c3.slider("Alert threshold", 0.01, 0.50, float(meta["threshold"]), 0.01,
                          help="Chosen on validation patients to maximise the challenge utility score.")

    pid = choice.split(" · ")[0]
    p = demo[demo.patient_id == pid].sort_values("hour").reset_index(drop=True)
    X = build_features(p)[meta["features"]]
    p["risk"] = booster.predict(X)
    alerts = alert_events(p["risk"].to_numpy() >= threshold, snooze=6)
    onset = int(p.loc[p.SepsisLabel == 1, "hour"].min()) + LABEL_SHIFT_HOURS if p.SepsisLabel.any() else None

    m1, m2, m3 = st.columns(3)
    m1.metric("Sepsis onset", f"hour {onset}" if onset is not None else "none")
    m2.metric("Alerts (6 h snooze)", len(alerts))
    useful = [a for a in alerts if onset is not None and onset - 12 <= a <= onset]
    if onset is not None:
        m3.metric("Warning before onset", f"{onset - useful[0]} h" if useful else "missed",
                  help="First alert in the 12 h before onset. Earlier alerts count as false alarms.")
    else:
        m3.metric("False alerts", len(alerts))

    base = alt.Chart(p).encode(x=alt.X("hour:Q", title="Hour in ICU"))
    risk_line = base.mark_line(color="#c0392b").encode(
        y=alt.Y("risk:Q", title="Predicted risk", scale=alt.Scale(domain=[0, max(0.5, p.risk.max())])),
        tooltip=["hour", alt.Tooltip("risk:Q", format=".3f")])
    layers = [risk_line, alt.Chart(pd.DataFrame({"y": [threshold]}))
              .mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")]
    if len(alerts):
        layers.append(alt.Chart(p.iloc[alerts]).mark_point(shape="triangle-up", size=120, filled=True,
                                                            color="#e67e22").encode(x="hour:Q", y="risk:Q"))
    if onset is not None:
        layers.append(alt.Chart(pd.DataFrame({"x": [onset]})).mark_rule(color="black", size=2)
                      .encode(x="x:Q"))
    st.altair_chart(alt.layer(*layers).properties(height=260), use_container_width=True)
    st.caption("Red: risk · dashed: threshold · orange ▲: alert · black line: clinical sepsis onset")

    vcols = st.columns(3)
    for i, v in enumerate(["HR", "Resp", "Temp", "SBP", "MAP", "O2Sat"]):
        d = p[["hour", v]].dropna()
        vcols[i % 3].altair_chart(
            alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=8), color="#34495e").encode(
                x=alt.X("hour:Q", title=None),
                y=alt.Y(f"{v}:Q", title=None, scale=alt.Scale(zero=False)),
            ).properties(height=140, title=NAMES[v]), use_container_width=True)

    st.subheader("Why this risk?")
    default_hour = int(useful[0]) if useful else int(p.risk.idxmax())
    h = st.slider("Hour", 0, len(p) - 1, default_hour)
    contrib = booster.predict(X.iloc[[h]], pred_contrib=True)[0]
    expl = pd.DataFrame({"feature": meta["features"], "shap": contrib[:-1],
                         "value": X.iloc[h].to_numpy()})
    expl = expl.reindex(expl.shap.abs().sort_values(ascending=False).index).head(8)
    expl["name"] = expl.feature.map(pretty)
    expl["value"] = expl.value.map(lambda v: "missing" if np.isnan(v) else f"{v:.4g}")
    expl["direction"] = np.where(expl.shap > 0, "raises risk", "lowers risk")
    st.write(f"Risk at hour {h}: **{p.risk[h]:.3f}**. Largest contributions (SHAP, log-odds):")
    st.altair_chart(
        alt.Chart(expl).mark_bar().encode(
            x=alt.X("shap:Q", title="Contribution to log-odds"),
            y=alt.Y("name:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["raises risk", "lowers risk"],
                                                           range=["#c0392b", "#2980b9"])),
            tooltip=["name", "value", alt.Tooltip("shap:Q", format=".3f")],
        ).properties(height=260), use_container_width=True)

def fmt(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    for c in t.columns:
        if c in ("sensitivity", "alert_ppv"):
            t[c] = t[c].map(lambda v: f"{v:.0%}")
        elif c in ("median_lead_h", "false_alerts_per_100_patient_days"):
            t[c] = t[c].map(lambda v: f"{v:.0f}")
        else:
            t[c] = t[c].map(lambda v: f"{v:.3f}")
    return t


with tab_results:
    r = load_results()
    st.markdown("Hospital A patients were split 70/15/15 by patient. Hospital B was held out entirely.")
    names = {"lgb": "LightGBM (this project)", "logreg": "Logistic regression",
             "sirs": "SIRS ≥ 2", "qsofa": "qSOFA ≥ 1 (2 items)"}
    cols = ["auroc", "auprc", "utility", "sensitivity", "median_lead_h",
            "false_alerts_per_100_patient_days", "alert_ppv"]
    labels = {"auroc": "AUROC", "auprc": "AUPRC", "utility": "Challenge utility",
              "sensitivity": "Septic patients warned", "median_lead_h": "Median warning (h)",
              "false_alerts_per_100_patient_days": "False alerts / 100 patient-days",
              "alert_ppv": "Alerts that were right", "threshold": "Threshold"}
    st.caption("A patient counts as warned only if an alert fires in the 12 h before sepsis onset; "
               "earlier alerts count as false alarms.")
    for key, title in (("test_A", "Held-out patients, hospital A"), ("external_B", "Unseen hospital B")):
        st.markdown(f"**{title}**")
        t = pd.DataFrame(r[key]).T.loc[list(names)][cols].astype(float).rename(index=names)
        st.dataframe(fmt(t).rename(columns=labels), use_container_width=True)
    st.markdown("**Operating points (hospital A test)** — moving the threshold trades missed sepsis for alarms")
    op = pd.DataFrame(r["operating_points_test_A"])[["threshold"] + cols[2:]].astype(float)
    st.dataframe(fmt(op).rename(columns=labels), use_container_width=True, hide_index=True)
