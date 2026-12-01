"""Load the PhysioNet 2019 sepsis challenge data into one table.

Each patient is a pipe-separated file with one row per ICU hour. Training set A
and set B come from two different US hospital systems, which lets us test
whether a model trained in one hospital still works in another.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
DEMOGRAPHICS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
LABEL = "SepsisLabel"

# Hours between the first positive label and clinical sepsis onset.
# The challenge labels hour t positive when t >= t_sepsis - 6.
LABEL_SHIFT_HOURS = 6


def _read_one(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|")
    df.insert(0, "patient_id", path.stem)
    df.insert(1, "hour", np.arange(len(df), dtype=np.int16))
    return df


def load_raw(raw_dir: str | Path, workers: int = 4) -> pd.DataFrame:
    """Read every patient file under raw_dir/setA and raw_dir/setB."""
    raw_dir = Path(raw_dir)
    frames = []
    for hospital in ("A", "B"):
        files = sorted((raw_dir / f"set{hospital}").glob("*.psv"))
        if not files:
            raise FileNotFoundError(f"no .psv files in {raw_dir / f'set{hospital}'}")
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_read_one, files, chunksize=256))
        df = pd.concat(parts, ignore_index=True)
        df.insert(1, "hospital", hospital)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    float_cols = VITALS + LABS + ["Age", "Unit1", "Unit2", "HospAdmTime"]
    df[float_cols] = df[float_cols].astype("float32")
    df["Gender"] = df["Gender"].astype("int8")
    df["ICULOS"] = df["ICULOS"].astype("int16")
    df[LABEL] = df[LABEL].astype("int8")
    return df


def patient_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: hospital, length of stay, sepsis status and onset hour."""
    g = df.groupby("patient_id", sort=False)
    out = pd.DataFrame({
        "hospital": g["hospital"].first(),
        "hours": g.size(),
        "septic": g[LABEL].max().astype(bool),
    })
    first_pos = df[df[LABEL] == 1].groupby("patient_id")["hour"].min()
    out["first_label_hour"] = first_pos
    out["onset_hour"] = first_pos + LABEL_SHIFT_HOURS
    # Septic on arrival: positive from the first ICU hour, so there is nothing
    # to predict in advance. Kept in hour-level metrics, excluded from lead time.
    out["septic_on_arrival"] = out["first_label_hour"].eq(0)
    return out
