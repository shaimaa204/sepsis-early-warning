import numpy as np
import pandas as pd

from sepsis.metrics import alert_events, bedside_metrics, normalized_utility, patient_utility
from sepsis.model import split_patients


def septic_labels(n=30, first_pos=20):
    y = np.zeros(n, dtype=int)
    y[first_pos:] = 1
    return y


def test_utility_never_alerting_septic_is_penalised():
    y = septic_labels()  # onset at hour 26, stay ends at 29
    u = patient_utility(y, np.zeros(30))
    # hours 27..29 after the optimal window, each -2/9 * (t - 26) + ... < 0
    assert u < 0


def test_utility_optimal_alert_is_best():
    y = septic_labels()
    t_sepsis = 26
    best = np.zeros(30, dtype=bool)
    best[t_sepsis - 12: t_sepsis + 4] = True
    early = np.zeros(30, dtype=bool)
    early[:5] = True
    assert patient_utility(y, best) > patient_utility(y, early)


def test_utility_false_alarm_cost():
    y = np.zeros(10, dtype=int)
    assert patient_utility(y, np.ones(10)) == -0.05 * 10
    assert patient_utility(y, np.zeros(10)) == 0


def test_normalized_utility_bounds():
    rows = []
    for p, (n, first) in enumerate([(30, 20), (40, None), (25, 15)]):
        y = np.zeros(n, dtype=int)
        if first is not None:
            y[first:] = 1
        for t in range(n):
            rows.append({"patient_id": f"p{p}", "SepsisLabel": y[t], "never": False})
    df = pd.DataFrame(rows)
    assert normalized_utility(df, "never") == 0.0
    # perfect predictor
    perfect = []
    for _, g in df.groupby("patient_id", sort=False):
        y = g.SepsisLabel.to_numpy()
        pr = np.zeros(len(y), dtype=bool)
        if y.any():
            ts = int(np.argmax(y)) + 6
            pr[max(0, ts - 12): ts + 4] = True
        perfect.extend(pr)
    df["perfect"] = perfect
    assert abs(normalized_utility(df, "perfect") - 1.0) < 1e-9


def test_alert_snooze():
    above = [0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1]
    assert alert_events(above, snooze=3).tolist() == [1, 5, 10]
    assert alert_events(above, snooze=0).tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 10]


def test_bedside_lead_time_and_false_alerts():
    rows = []
    # septic: first label at hour 20 -> onset 26; risk crosses at hour 16
    for t in range(30):
        rows.append({"patient_id": "s", "SepsisLabel": int(t >= 20), "risk": float(t >= 16)})
    # non-septic, 48h, two separate alert episodes
    for t in range(48):
        rows.append({"patient_id": "n", "SepsisLabel": 0, "risk": float(t in (5, 30))})
    m = bedside_metrics(pd.DataFrame(rows), "risk", 0.5)
    assert m["sensitivity"] == 1.0
    assert m["median_lead_h"] == 10
    # 2 false alerts over 48 + 27 monitored hours (septic patient until onset)
    assert abs(m["false_alerts_per_100_patient_days"] - 100 * 2 / (75 / 24)) < 1e-9
    assert m["alert_ppv"] == 0.5  # useful alerts at 16 and 23; two false ones


def test_alert_too_early_is_not_a_detection():
    # onset at hour 46; the only alert is at hour 2, 44 hours early
    rows = [{"patient_id": "s", "SepsisLabel": int(t >= 40), "risk": float(t == 2)} for t in range(50)]
    m = bedside_metrics(pd.DataFrame(rows), "risk", 0.5)
    assert m["sensitivity"] == 0.0
    assert m["alert_ppv"] == 0.0


def test_patient_split_has_no_overlap():
    summary = pd.DataFrame({
        "hospital": ["A"] * 100 + ["B"] * 10,
        "septic": [i % 10 == 0 for i in range(110)],
    }, index=[f"p{i}" for i in range(110)])
    s = split_patients(summary, "A")
    sets = [set(v) for v in s.values()]
    assert sum(len(x) for x in sets) == 100
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert all(len(x & {f"p{i}" for i in range(100, 110)}) == 0 for x in sets)
