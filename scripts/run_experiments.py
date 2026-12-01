"""Train and evaluate everything reported in the README.

    python scripts/run_experiments.py --raw data/raw

Writes the model to models/, numbers to reports/results.json, figures to
reports/, and a small demo sample to data/demo_patients.parquet.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sepsis.data import LABEL, load_raw, patient_summary  # noqa: E402
from sepsis.features import build_features  # noqa: E402
from sepsis.metrics import bedside_metrics, hourly_metrics, normalized_utility  # noqa: E402
from sepsis.model import choose_threshold, split_patients, train_lgb, train_logistic  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_or_build(raw_dir: Path, cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_path, feat_path = cache / "raw.parquet", cache / "features.parquet"
    if raw_path.exists() and feat_path.exists():
        return pd.read_parquet(raw_path), pd.read_parquet(feat_path)
    log("reading patient files")
    df = load_raw(raw_dir).sort_values(["patient_id", "hour"]).reset_index(drop=True)
    log(f"{len(df):,} hours from {df['patient_id'].nunique():,} patients; building features")
    feats = build_features(df)
    cache.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw_path)
    feats.to_parquet(feat_path)
    return df, feats


def evaluate(frame: pd.DataFrame, risk_col: str, threshold: float) -> dict:
    frame["_pred"] = frame[risk_col] >= threshold
    out = hourly_metrics(frame[LABEL].to_numpy(), frame[risk_col].to_numpy())
    out["utility"] = normalized_utility(frame, "_pred")
    out.update(bedside_metrics(frame, risk_col, threshold))
    frame.drop(columns="_pred", inplace=True)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--cache", default="data/cache")
    args = ap.parse_args()

    df, X = load_or_build(Path(args.raw), Path(args.cache))
    y = df[LABEL].to_numpy()
    summary = patient_summary(df)
    results: dict = {"data": {
        "hours": int(len(df)),
        "patients": int(len(summary)),
        "by_hospital": {
            h: {"patients": int((s := summary[summary.hospital == h]).shape[0]),
                "septic": int(s.septic.sum()),
                "septic_on_arrival": int(s.septic_on_arrival.sum())}
            for h in ("A", "B")
        },
        "features": int(X.shape[1]),
    }}

    split = split_patients(summary, "A")
    pid = df["patient_id"]
    idx = {k: pid.isin(v).to_numpy() for k, v in split.items()}
    idx["B"] = (df["hospital"] == "B").to_numpy()
    results["split_patients"] = {k: int(len(v)) for k, v in split.items()}
    results["split_patients"]["B"] = int((summary.hospital == "B").sum())

    # 1. Main model: LightGBM, early-stopped on validation patients.
    log("training LightGBM")
    booster = train_lgb(X[idx["train"]], y[idx["train"]], X[idx["val"]], y[idx["val"]])
    results["lgb_rounds"] = booster.best_iteration

    # 2. Baselines: logistic regression on the same features, and bedside scores.
    log("training logistic regression")
    logit = train_logistic(X[idx["train"]], y[idx["train"]])

    frames = {}
    for part in ("val", "test", "B"):
        f = df.loc[idx[part], ["patient_id", "hour", LABEL]].copy()
        f["lgb"] = booster.predict(X[idx[part]], num_iteration=booster.best_iteration)
        f["logreg"] = logit.predict_proba(X[idx[part]])[:, 1]
        f["sirs"] = X.loc[idx[part], "sirs"].to_numpy() / 4
        f["qsofa"] = X.loc[idx[part], "qsofa_partial"].to_numpy() / 2
        frames[part] = f

    log("choosing thresholds on validation patients")
    thresholds, sweeps = {}, {}
    for model in ("lgb", "logreg"):
        thresholds[model], sweeps[model] = choose_threshold(frames["val"], model)
    # Bedside scores have few levels: "alert when >= 2 SIRS criteria" / "qSOFA >= 1".
    thresholds["sirs"], thresholds["qsofa"] = 0.5, 0.5
    results["thresholds"] = thresholds

    log("evaluating")
    results["test_A"] = {m: evaluate(frames["test"], m, t) for m, t in thresholds.items()}
    results["external_B"] = {m: evaluate(frames["B"], m, t) for m, t in thresholds.items()}

    # Operating points: what a hospital trades off when moving the threshold.
    results["operating_points_test_A"] = [
        evaluate(frames["test"], "lgb", t) for t in (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30)
    ]

    # 3. The leakage experiment: same model, rows split at random instead of patients.
    log("leakage experiment: row-level split")
    a_rows = np.flatnonzero((df["hospital"] == "A").to_numpy())
    rng = np.random.default_rng(0)
    rng.shuffle(a_rows)
    n = len(a_rows)
    tr, va, te = a_rows[: int(.7 * n)], a_rows[int(.7 * n): int(.85 * n)], a_rows[int(.85 * n):]
    leaky = train_lgb(X.iloc[tr], y[tr], X.iloc[va], y[va])
    leaky_risk = leaky.predict(X.iloc[te], num_iteration=leaky.best_iteration)
    leaky_on_B = leaky.predict(X[idx["B"]], num_iteration=leaky.best_iteration)
    from sklearn.metrics import roc_auc_score
    results["leakage"] = {
        "row_split_auroc_on_held_out_rows": round(roc_auc_score(y[te], leaky_risk), 4),
        "patient_split_auroc_on_test_A": results["test_A"]["lgb"]["auroc"],
        "row_split_model_auroc_on_B": round(roc_auc_score(y[idx["B"]], leaky_on_B), 4),
        "patient_split_model_auroc_on_B": results["external_B"]["lgb"]["auroc"],
    }

    # 4. Calibration per decile on test A and B.
    calib = {}
    for part in ("test", "B"):
        f = frames[part]
        bins = pd.qcut(f["lgb"], 10, duplicates="drop")
        c = f.groupby(bins, observed=True).agg(predicted=("lgb", "mean"), observed=(LABEL, "mean"))
        calib[part] = c.round(4).reset_index(drop=True).to_dict("records")
    results["calibration"] = calib

    # 5. Global feature importance (mean |SHAP|) on a sample of test-A hours.
    log("SHAP")
    import shap
    sample = X[idx["test"]].sample(20000, random_state=0)
    sv = shap.TreeExplainer(booster).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(0), index=sample.columns).sort_values(ascending=False)
    results["top_features"] = imp.head(20).round(4).to_dict()

    # 6. Ablation: drop features that describe *when clinicians measured*
    #    (hours since measured, test counts, lab-ordering rate) and keep only values.
    log("ablation: physiology-only features")
    process = [c for c in X.columns
               if c.endswith(("_hrs_since", "_n_tests")) or c in ("labs_ordered_last24h", "ICULOS")]
    keep = [c for c in X.columns if c not in process]
    phys = train_lgb(X.loc[idx["train"], keep], y[idx["train"]], X.loc[idx["val"], keep], y[idx["val"]])
    abl = {"n_process_features_removed": len(process)}
    for part, name in (("test", "test_A"), ("B", "external_B")):
        r_phys = phys.predict(X.loc[idx[part], keep], num_iteration=phys.best_iteration)
        abl[name] = {"all_features_auroc": results[name]["lgb"]["auroc"],
                     "physiology_only_auroc": round(roc_auc_score(y[idx[part]], r_phys), 4)}
    results["ablation_process_features"] = abl

    # Save artefacts.
    models = ROOT / "models"
    reports = ROOT / "reports"
    models.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    booster.save_model(models / "lgb.txt", num_iteration=booster.best_iteration)
    (models / "meta.json").write_text(json.dumps(
        {"threshold": thresholds["lgb"], "features": list(X.columns)}, indent=1))
    sweeps["lgb"].to_csv(reports / "threshold_sweep_val.csv", index=False)
    (reports / "results.json").write_text(json.dumps(results, indent=1, default=float))

    # Demo sample for the app: hospital-B patients (never seen in training).
    rng = np.random.default_rng(7)
    sb = summary[(summary.hospital == "B")]
    sep = sb[sb.septic & ~sb.septic_on_arrival & (sb.onset_hour >= 12)].index.to_numpy()
    non = sb[~sb.septic & (sb.hours >= 24)].index.to_numpy()
    demo_ids = np.concatenate([rng.choice(sep, 60, replace=False), rng.choice(non, 60, replace=False)])
    demo = df[df.patient_id.isin(demo_ids)]
    (ROOT / "data").mkdir(exist_ok=True)
    demo.to_parquet(ROOT / "data" / "demo_patients.parquet", index=False)

    log("done")
    print(json.dumps({k: results[k] for k in ("test_A", "external_B", "leakage")}, indent=1))


if __name__ == "__main__":
    main()
