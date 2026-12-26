# ML-10 Workshop Machine Failure Forecaster

An offline, human-in-the-loop maintenance decision-support project. It is not
machine-control software and does not guarantee that failures will be prevented.

## Project status

The offline application and full workshop workflow are implemented. The supplied
SRS file was not available in the workspace, so acceptance tests AT-01 to AT-03
remain an SRS reconciliation item. Current tests and requirement mappings are
provisional and trace to the requirements stated in the project request. The
dashboard includes evaluation, capacity planning, alert receipts, replay,
feedback/override audit, and CSV exports. All generated data and metrics are
synthetic; they are not evidence of real-machine performance.

Install dependencies and the local package in the VS Code terminal:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pytest
```

Run the offline app from the project root. The checked-in Streamlit settings bind
to loopback and disable usage-stat collection:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

The optional HTTP backend runs separately on loopback:

```powershell
.\.venv\Scripts\python.exe run_backend.py
```

Open `http://127.0.0.1:8000/docs` for the interactive API or
`http://127.0.0.1:8000/api/health` for the backend status. The backend uses
the same synthetic demo, scheduling, alert receipt, and local SQLite audit
services as the Streamlit interface.

Edit [config.json](config.json) to change the simulation seed and size, fault
horizon, technician capacity, costs, or machine-held-out run. The simulator
returns a new in-memory DataFrame; it does not overwrite or modify a raw-data
file.

## Data-generation rules

- Each machine is sampled at a fixed interval. `operating_hours` counts elapsed
  operating time since the most recent scheduled maintenance reset.
- Fault occurrence is sampled once per machine using the configured probability.
  The simulator adds a modest 24-hour pre-fault sensor drift and a clearly
  separated post-fault sensor shift. Faults are intentionally uncommon.
- Temperature, vibration, and load include seeded random noise. Each of these
  readings can independently be missing at the configured sensor-gap rate;
  operating hours and event metadata are not dropped.
- Scheduled maintenance is marked at its event timestamp and resets
  `operating_hours` to zero. It does not rewrite earlier readings.
- `fault_date` and `censoring_flag` are outcome metadata, not model inputs.
  `build_features` selects only the four approved sensor measurements and
  excludes observations at or after the known fault.

See [docs/data_generation.md](docs/data_generation.md) for the label-window and
censoring contract.

## Phase 3: candidate models and evaluation

`src/failure_forecaster/models.py` compares an operating-age-only logistic
baseline, class-weighted logistic regression on all approved readings, and
LightGBM. Each candidate uses median imputation fitted on training data; the
logistic models also standardize their inputs. `src/failure_forecaster/evaluation.py`
provides timestamp-ordered evaluation with a horizon-sized purge at the split,
and seeded whole-machine holdout. The holdout name, machine fraction, random
seed, and temporal training fraction are editable under `holdout_run` in
[config.json](config.json).

The metrics are PR-AUC (average precision), event recall (unique represented
faults alerted within the configured horizon), mean lead time for detected
faults, and false alert episodes per observed machine-day. An alert episode
re-arms after one configured fault horizon without an alert. Evaluations use
known labels only. The default alert threshold is a raw score cutoff of `0.5`,
not a capacity-optimized or calibrated operating point.

## Phase 4: capacity planning

`src/failure_forecaster/scheduling.py` ranks same-day machine candidates by
score, applies the configured inspection-hour budget, and prevents repeat
inspections of one machine within a fault horizon. `analyze_capacity` sweeps
technician hours and returns detected and missed fault event IDs, false alarm
inspections, and estimated inspection/missed-failure costs. Fault outcomes are
used only for retrospective sweep metrics, never to select inspections.

## Phase 5: trustworthy alert receipts

`src/failure_forecaster/calibration.py` fits sigmoid calibration only from
out-of-sample scores. It refuses calibration when either class has fewer than
five held-out observations by default; it does not silently return raw scores
as confidence. Correlated sensor rows may represent fewer independent fault
events, so fitted confidence remains a workshop estimate rather than a
reliability guarantee.
`src/failure_forecaster/trust.py` reports sensor completeness, new machines,
and readings outside the training 1st–99th percentile range.
`src/failure_forecaster/alerts.py` combines that context with SHAP contributions
and one-feature median substitutions to produce a receipt: why the model score
is high, which readings are missing, and which substitutions reduce the model
score. The substitutions describe model sensitivity, not causal effects or
maintenance instructions. If calibration is unavailable or inputs are
unfamiliar, the receipt uses `review_unknown` rather than claiming calibrated
confidence.

## Phase 6: offline replay and audit

`src/failure_forecaster/replay.py` provides a deterministic step-through
`OfflineReplay`. A replay frame contains only as-of features, risk score, and
sensor trust; actual labels and fault dates are available only through an
explicit `reveal_actual()` call for the current frame.
`src/failure_forecaster/audit.py` stores alert receipts, technician confirm/reject
feedback, and inspect/dismiss overrides in local SQLite. Application-level
triggers prevent updates and deletes so corrections are recorded as new
interactions. No alert or technician data is sent to a remote service.

## Phase 7: interactive workshop app

Run [app.py](app.py) with Streamlit to compare the models, inspect the two
holdout evaluations, vary technician capacity, review missed event IDs and
assumed costs, inspect an alert receipt, record technician feedback/overrides,
and step through the final time-held-out segment before revealing outcomes. The
SQLite file is created locally at `data/audit.sqlite3` when an alert is opened
for feedback. No remote services are required.

## Documentation and evidence

- [Synthetic data manifest](docs/data_manifest.md) and
  [generation/label rules](docs/data_generation.md)
- [Provisional requirement-to-test matrix](docs/requirement_test_matrix.md)
- [Seeded experiment log](docs/experiment_log.md)
- [AI-use disclosure](docs/ai_usage_disclosure.md)
- [4-minute demo script](docs/demo_script.md)

The experiment log reports one seeded synthetic run. It must not be generalized
to operating equipment. The missing SRS is needed before authoring its exact
acceptance tests, SRS PDF, or Section 12 final report.
