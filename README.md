# 🩺 Sepsis Early Warning — ICU risk model tested on an unseen hospital

**Shaimaa AlQahwaji** · AI Engineer · [GitHub](https://github.com/shaimaa204) · [LinkedIn](https://www.linkedin.com/in/shaimaa-alqahwaji-6bb501252)

An hourly sepsis risk score for ICU patients, built on 40,336 real ICU stays from two US hospital systems (PhysioNet/CinC Challenge 2019). The model is trained on hospital A and tested on hospital B, which it never saw. It is evaluated the way a bedside alarm would be used: how many septic patients get a warning in time, how early, and how many false alarms the nurses would have to deal with.

![Demo: choosing a hospital-B patient who develops sepsis, the risk curve with an alert 12 hours before onset, vital signs, the SHAP explanation updating as the hour changes, a patient without sepsis and no alerts, and the results tables](docs/demo.gif)

*Two patients from hospital B, which the model never saw. The first develops sepsis: the first alert (▲) fires 12 hours before clinical onset (black line), and SHAP shows which measurements drove the risk at each hour. The second never develops sepsis and gets no alerts. These two were picked as clear examples; the tables below give the rates over all patients.*

> Research project on public data. Not a medical device and not for clinical use.

## Why this project

Sepsis kills more people in hospital than almost any other condition, and each hour of delayed treatment raises mortality. Hospitals already use rule-based screens (SIRS, qSOFA), but these fire so often that staff start ignoring them (*alert fatigue*). The questions here are practical ones:

1. Can a model trained on routine vitals and labs warn **hours before** onset?
2. Does it still work in **another hospital**?
3. How many **false alarms** per patient-day does it cost?

## How it works

```text
40,336 ICU stays, one row per hour (8 vitals, 26 labs, demographics)
        │
        ▼
Causal features (only data up to hour t)          153 features
  latest value, hours since measured, number of tests,
  6-hour mean / min / max / variability / change, change since admission,
  shock index, BUN/creatinine, SIRS, qSOFA (2 items)
        │
        ▼
LightGBM, trained on hospital A (patient-level 70/15/15 split)
        │                    threshold chosen on validation patients
        ▼                    to maximise the challenge utility score
Hourly risk ─► alert when risk ≥ threshold (re-alert at most every 6 h)
        │
        ├─► test: held-out hospital-A patients
        └─► external test: all 20,000 hospital-B patients
```

| Decision | Why |
| --- | --- |
| Split **by patient**, never by row | Hours of the same stay are almost identical. A row split puts the test patients in training (see below). |
| **External test** on a second hospital | The A→B drop is the number a hospital deploying this would actually see. |
| **Causal** features only | A test recomputes features on truncated stays and checks they are identical, so no feature can see the future. |
| Bedside metrics, not just AUROC | AUROC says nothing about alarm burden. Every model is reported with *patients warned*, *median warning time* and *false alerts per 100 patient-days*. |
| SHAP per hour | A nurse needs to know *why* the alarm fired. LightGBM's built-in SHAP values explain each hour in the demo. |

## Results

Hour-level AUROC/AUPRC; patient-level alert metrics at the threshold chosen on validation patients (0.0225). A patient counts as **warned** only if an alert fires in the 12 hours before onset (the window the challenge rewards). Earlier alerts count as false alarms. Patients already septic on ICU arrival are excluded from "warned" because there is nothing to predict for them.

**Held-out patients, hospital A** (3,051 patients, 240 develop sepsis after arrival)

| Model | AUROC | AUPRC | Utility | Septic patients warned | Median warning | False alerts / 100 patient-days | Alerts that were right |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **LightGBM** | **0.829** | **0.111** | **0.434** | 85% | 8 h | **90** | **8%** |
| Logistic regression (same features) | 0.802 | 0.095 | 0.399 | 85% | 8 h | 97 | 7% |
| SIRS ≥ 2 | 0.611 | 0.031 | 0.074 | 81% | 8 h | 178 | 3% |
| qSOFA ≥ 1 (2 of 3 items) | 0.579 | 0.027 | 0.038 | 86% | 8 h | 219 | 3% |

**Unseen hospital B** (20,000 patients, 919 develop sepsis after arrival)

| Model | AUROC | AUPRC | Utility | Septic patients warned | Median warning | False alerts / 100 patient-days | Alerts that were right |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **LightGBM** | **0.792** | **0.064** | **0.300** | 71% | 8 h | **52** | **6%** |
| Logistic regression | 0.740 | 0.058 | 0.205 | 66% | 8 h | 69 | 5% |
| SIRS ≥ 2 | 0.665 | 0.028 | −0.014 | 78% | 8 h | 139 | 3% |
| qSOFA ≥ 1 (2 of 3 items) | 0.579 | 0.018 | −0.180 | 78% | 8 h | 192 | 2% |

*Utility* is the official challenge score: 1 = perfect, 0 = never alerting, negative = worse than silence.

What this shows:

- **Against the bedside screens:** at about the same share of septic patients warned, the model raises **half the false alarms of SIRS** (90 vs 178 per 100 patient-days) and **less than half of qSOFA's**. In hospital B, SIRS and qSOFA score below zero on the challenge utility: their false alarms cost more than their warnings earn.
- **Hospital shift:** AUROC drops from 0.829 to 0.792 and utility from 0.43 to 0.30 in the new hospital. The threshold tuned on hospital A warns fewer patients there (71% vs 85%), so a hospital would need to re-tune it locally. Logistic regression loses more (0.802 → 0.740).
- **An honest view of alarms:** even the best model is right in about **1 of 13 alerts**. Sepsis is rare at any given hour (2% of hours), so this is the realistic cost of warning 85% of patients 8 hours early. The threshold sets the trade-off:

| Threshold | Septic patients warned | False alerts / 100 patient-days | Alerts that were right |
| --- | --- | --- | --- |
| 0.01 | 96% | 192 | 4% |
| 0.02 | 87% | 101 | 7% |
| 0.03 | 77% | 66 | 9% |
| 0.05 | 57% | 37 | 11% |
| 0.10 | 41% | 17 | 16% |
| 0.20 | 25% | 6 | 21% |

*(hospital-A test patients; `reports/results.json` has every number)*

## Three mistakes the evaluation catches

### 1. Splitting by row: AUROC 0.995 that falls apart

The same model trained on a random **row** split of hospital A scores **AUROC 0.995** on its held-out rows. Hours of one stay are near-copies of each other, so it is mostly recognising patients it has already seen. On the patient-level split the same model scores **0.829**. On hospital B, the row-split model is **worse** than the honest one (0.717 vs 0.792): early stopping on leaked rows let it memorise patients instead of learning sepsis.

### 2. "90% of patients warned, 41 hours ahead"

The first version counted a patient as warned if **any** alert fired before onset. That gave 90% sensitivity with a 41-hour median warning, and even SIRS looked as good (92%, 42 h). Those were alerts on day one for sepsis on day three: no clinician would act on them, and they are really false alarms. Requiring the alert to fall in the 12 hours before onset gives the numbers above (85%, 8 h) and shows the real gap between the model and SIRS: about half as many false alarms. `tests/test_metrics.py::test_alert_too_early_is_not_a_detection` keeps this rule in place.

### 3. The model partly learns what clinicians do, not only what the patient has

The two most important features (mean |SHAP|) are not vital signs. They are **hours since FiO2 was last recorded** and **hours in the ICU**. When a clinician starts recording oxygen settings or ordering lactate, they are already worried about the patient. The model picks up that worry. An ablation removes all 62 features about *when* things were measured, plus time in ICU:

| | All features | Measured values only |
| --- | --- | --- |
| AUROC, hospital A test | 0.829 | 0.786 |
| AUROC, hospital B | 0.792 | 0.740 |

These features help in both hospitals, so they stay in. But they mean the model would change behaviour if a hospital changed its testing routine, and that needs monitoring after deployment. Time in ICU is also affected by how the dataset was built: every septic record ends about 10 hours after its first positive label, while non-septic stays run to discharge.

## Calibration

On held-out hospital-A patients, predicted risk tracks the observed rate within each decile (top decile: 12.5% predicted vs 10.3% observed). In hospital B the top decile is over-confident (12.4% vs 6.8%), which is another reason to recalibrate before using it in a new hospital.

## Run it

Requires Python 3.11+.

```bash
pip install -r requirements-dev.txt

# 1. Download the data (~315 MB, 40,336 small files, open access)
python scripts/download_data.py            # -> data/raw/setA, data/raw/setB

# 2. Features, training, every experiment above (~8 minutes on 4 CPU cores)
python scripts/run_experiments.py          # -> models/, reports/results.json

# 3. Demo (uses the bundled model and 120 hospital-B patients; no download needed)
streamlit run app/streamlit_app.py
```

## Tests

```bash
python -m pytest -q
```

12 tests, no data download needed:
- **No look-ahead:** features at hour *t* are identical when later hours are removed, and do not depend on other patients.
- **Utility score:** matches the challenge definition (never alerting = 0, best alerts = 1, false-alarm cost).
- **Alert logic:** 6-hour snooze, 12-hour warning window, an alert 44 hours early does not count as a warning.
- **Splits:** no patient appears in two splits, and hospital B never appears in training.

GitHub Actions runs `ruff check .` and the tests on every push.

## Project structure

```text
sepsis/
  data.py        load the hourly patient files, per-patient summary (onset hour, septic on arrival)
  features.py    153 causal features
  model.py       patient-level split, LightGBM, logistic regression, threshold choice
  metrics.py     challenge utility, alert events, bedside metrics
scripts/
  download_data.py      download PhysioNet 2019 training sets A and B
  run_experiments.py    everything in Results, writes reports/results.json
app/streamlit_app.py    patient timeline, alerts, SHAP explanation, results tables
tests/                  pytest, no data needed
```

## Limitations

- Two US hospital systems from before 2019. Patient mix and testing routines differ in other countries, including Jordan; the A→B drop is a lower bound on what a new site would see.
- The sepsis label follows Sepsis-3 as derived by the challenge organisers from records, not a clinician's diagnosis.
- No mental-status data (GCS), so qSOFA uses 2 of its 3 items, which handicaps that baseline.
- Hour-level retrospective evaluation; a real alarm would need a prospective silent trial.

## Author

Shaimaa AlQahwaji: design, data pipeline, modelling, evaluation and demo. Code released under the MIT License.

## Data and credit

Reyna MA, Josef CS, Jeter R, et al. *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.* Critical Care Medicine 48(2):210–217, 2020. Data from [PhysioNet](https://physionet.org/content/challenge-2019/1.0.0/) (Goldberger et al., 2000), open access under the Creative Commons Attribution 4.0 license. `data/demo_patients.parquet` holds 120 unchanged patient records from training set B.
