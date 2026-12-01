import numpy as np
import pandas as pd

from sepsis.data import DEMOGRAPHICS, LABEL, LABS, VITALS
from sepsis.features import NEVER_MEASURED, build_features


def fake_patients(n_patients=3, hours=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        for h in range(hours):
            r = {c: (rng.normal(80, 10) if rng.random() < 0.6 else np.nan) for c in VITALS}
            r.update({c: (rng.normal(5, 1) if rng.random() < 0.1 else np.nan) for c in LABS})
            r.update({"Age": 60.0, "Gender": 1, "Unit1": 1.0, "Unit2": 0.0,
                      "HospAdmTime": -1.0, "ICULOS": h + 1, LABEL: 0})
            r.update({"patient_id": f"p{p}", "hour": h, "hospital": "A"})
            rows.append(r)
    df = pd.DataFrame(rows)
    return df[["patient_id", "hospital", "hour"] + VITALS + LABS + DEMOGRAPHICS + [LABEL]]


def test_features_use_no_future_data():
    """Features at hour t must not change when later hours are added."""
    df = fake_patients()
    full = build_features(df)
    for cut in (1, 5, 13, 29):
        part = df[df["hour"] < cut].reset_index(drop=True)
        trunc = build_features(part)
        ref = full[df["hour"].to_numpy() < cut].reset_index(drop=True)
        pd.testing.assert_frame_equal(trunc, ref)


def test_features_do_not_mix_patients():
    """A patient's features do not depend on which other patients are present."""
    df = fake_patients()
    full = build_features(df)
    alone = build_features(df[df.patient_id == "p1"].reset_index(drop=True))
    pd.testing.assert_frame_equal(alone, full[df.patient_id == "p1"].reset_index(drop=True))


def test_hours_since_measured():
    df = fake_patients(1, 6)
    df["Lactate"] = [np.nan, 2.0, np.nan, np.nan, 3.0, np.nan]
    f = build_features(df)
    assert f["Lactate_hrs_since"].tolist() == [NEVER_MEASURED, 0, 1, 2, 0, 1]
    assert f["Lactate_last"].tolist()[1:] == [2.0, 2.0, 2.0, 3.0, 3.0]
    assert f["Lactate_n_tests"].tolist() == [0, 1, 1, 1, 2, 2]


def test_label_not_in_features():
    f = build_features(fake_patients())
    assert not any("Sepsis" in c for c in f.columns)
