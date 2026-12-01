"""Evaluation: the challenge utility score and bedside alert metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .data import LABEL_SHIFT_HOURS

# Utility parameters from the PhysioNet/CinC 2019 challenge.
DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3
MAX_U_TP, MIN_U_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0


def patient_utility(labels: np.ndarray, preds: np.ndarray) -> float:
    """Utility of binary hourly predictions for one patient (challenge definition).

    Rewards alerts 12h to 3h around sepsis onset (most at 6h before),
    penalises missed sepsis after onset and charges a small cost per false alert.
    """
    labels = np.asarray(labels)
    preds = np.asarray(preds).astype(bool)
    n = len(labels)
    septic = bool(labels.any())
    t_sepsis = int(np.argmax(labels)) - DT_OPTIMAL if septic else np.inf

    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b1 = -m1 * DT_EARLY
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b2 = -m2 * DT_LATE
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b3 = -m3 * DT_OPTIMAL

    u = np.zeros(n)
    for t in range(n):
        if t > t_sepsis + DT_LATE:
            continue
        if septic:
            d = t - t_sepsis
            if preds[t]:
                u[t] = max(m1 * d + b1, U_FP) if d <= DT_OPTIMAL else m2 * d + b2
            elif d > DT_OPTIMAL:
                u[t] = m3 * d + b3
        else:
            u[t] = U_FP if preds[t] else U_TN
    return float(u.sum())


def normalized_utility(df: pd.DataFrame, pred_col: str, label_col: str = "SepsisLabel") -> float:
    """Challenge score: 1 = perfect, 0 = never alerting."""
    observed = best = inaction = 0.0
    for _, p in df.groupby("patient_id", sort=False):
        labels = p[label_col].to_numpy()
        n = len(labels)
        best_pred = np.zeros(n, dtype=bool)
        if labels.any():
            t_sepsis = int(np.argmax(labels)) - DT_OPTIMAL
            best_pred[max(0, t_sepsis + DT_EARLY): min(t_sepsis + DT_LATE + 1, n)] = True
        observed += patient_utility(labels, p[pred_col].to_numpy())
        best += patient_utility(labels, best_pred)
        inaction += patient_utility(labels, np.zeros(n, dtype=bool))
    return (observed - inaction) / (best - inaction)


def alert_events(above: np.ndarray, snooze: int = 6) -> np.ndarray:
    """Hours at which an alert fires: risk above threshold, and no alert in the
    previous `snooze` hours (a nurse silences a repeating alarm)."""
    fired = []
    last = -10**9
    for t, a in enumerate(np.asarray(above, dtype=bool)):
        if a and t - last > snooze:
            fired.append(t)
            last = t
    return np.array(fired, dtype=int)


def bedside_metrics(df: pd.DataFrame, risk_col: str, threshold: float,
                    snooze: int = 6, window: int = 12) -> dict:
    """Patient-level view of an alert threshold.

    An alert is *useful* if it fires in the `window` hours before clinical
    sepsis onset (the window the challenge utility rewards). Any other alert
    before onset, in a septic or a non-septic patient, is a false alert:
    an alarm 40 hours early is not actionable. Hours after onset are ignored.

    - sensitivity: share of septic patients (not septic on arrival) with a
      useful alert
    - median_lead_h: hours from the first useful alert to onset (at most `window`)
    - false_alerts_per_100_patient_days: false alerts per monitored time
    - alert_ppv: useful alerts / all alerts
    """
    detected, lead_times, n_septic = 0, [], 0
    useful_total, false_total, monitored_hours = 0, 0, 0
    for _, p in df.groupby("patient_id", sort=False):
        labels = p["SepsisLabel"].to_numpy()
        alerts = alert_events(p[risk_col].to_numpy() >= threshold, snooze)
        if labels.any():
            first = int(np.argmax(labels))
            onset = first + LABEL_SHIFT_HOURS
            alerts = alerts[alerts <= onset]
            useful = alerts[alerts >= onset - window]
            useful_total += len(useful)
            false_total += len(alerts) - len(useful)
            monitored_hours += min(len(labels), onset + 1)
            if first == 0:
                continue  # septic on arrival: nothing to predict ahead
            n_septic += 1
            if len(useful):
                detected += 1
                lead_times.append(onset - useful[0])
        else:
            false_total += len(alerts)
            monitored_hours += len(labels)
    return {
        "threshold": threshold,
        "septic_patients": n_septic,
        "sensitivity": detected / max(n_septic, 1),
        "median_lead_h": float(np.median(lead_times)) if lead_times else float("nan"),
        "false_alerts_per_100_patient_days": 100 * false_total / max(monitored_hours / 24, 1e-9),
        "alert_ppv": useful_total / max(useful_total + false_total, 1),
    }


def hourly_metrics(y: np.ndarray, risk: np.ndarray) -> dict:
    return {
        "auroc": roc_auc_score(y, risk),
        "auprc": average_precision_score(y, risk),
        "brier": brier_score_loss(y, risk),
        "prevalence": float(np.mean(y)),
    }
