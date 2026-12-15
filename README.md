# Real-Time Fraud Detection: ML Scoring Layer

[![Tests](https://github.com/DiegoTDDD/realtime-fraud-detection-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/DiegoTDDD/realtime-fraud-detection-ml/actions/workflows/tests.yml)
[![Pipeline check](https://github.com/DiegoTDDD/realtime-fraud-detection-ml/actions/workflows/pipeline-check.yml/badge.svg)](https://github.com/DiegoTDDD/realtime-fraud-detection-ml/actions/workflows/pipeline-check.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Problem.** A streaming fraud monitor that only counts transactions tells a fraud team what already happened. To act while a card is being abused, each transaction needs a fraud score the moment it arrives, and that score is only useful if the team can trust how many alerts it will raise and which kinds of fraud it misses.

**Solution.** An XGBoost classifier, trained offline, scores every transaction of a live Kafka stream inside Spark Structured Streaming. Each card's recent history lives in Spark's state store, so a restart loses nothing, and every prediction is written to Delta exactly once. A monitor checks live precision, recall and input drift against written thresholds and raises an alert; a dashboard shows them per fraud pattern.

- **Live dashboard:** [realtime-fraud-detection-ml.streamlit.app](https://realtime-fraud-detection-ml.streamlit.app)
- **Model card:** [`docs/model_card.md`](docs/model_card.md) (data, metrics per pattern, limitations, risks)
- **Design decisions:** [`docs/adr/`](docs/adr/README.md)
- **Builds on:** [realtime-fraud-streaming](https://github.com/DiegoTDDD/realtime-fraud-streaming) (producer and Redpanda broker)
- **Case study:** [`docs/case_study.pdf`](docs/case_study.pdf)

---

## Results

### On real card transactions

The model trains on the stream's own synthetic transactions (below), whose fraud patterns are simple and fixed. To show what the same recipe does on real fraud, it is also run on 284,807 real card transactions from European cardholders over two days of September 2013, 492 of them fraud (Dal Pozzolo et al., 2015; [OpenML 1597](https://www.openml.org/d/1597), checksum-pinned). Same time split (60/20/20), same XGBoost parameters with class weights, threshold chosen on the validation period, numbers from the test period (the last 7.7 hours, 56,962 transactions, 75 frauds). The real set has no card identifier, so the per-card features of the stream cannot be built: this tests the learning recipe, not the streaming state ([ADR 0010](docs/adr/0010-real-data-benchmark.md)).

| Test period, threshold at 80% precision on validation | XGBoost (this recipe) | Logistic regression |
|---|---|---|
| PR-AUC (95% bootstrap interval) | **0.781** (0.686 to 0.862) | 0.748 (0.631 to 0.855) |
| Frauds caught | **57 of 75 (76%)** | 52 of 75 (69%) |
| Precision of the alerts | 89% (64 alerts, 7 false) | 87% (60 alerts, 8 false) |
| Share of the fraud amount caught | 66% | 61% |

On real data the model finds three in four frauds with about one false alarm in nine alerts, far from the 0.99 PR-AUC of the synthetic set. The intervals overlap: with 75 test frauds, the data does not show that XGBoost beats the linear baseline. `python training/real_benchmark.py` reproduces every number, and the [real-data check](.github/workflows/real-data-check.yml) reruns it each Monday and fails if one moves.

![Precision-recall curve on real transactions](docs/screenshots/real_pr_curve.png)

### On the synthetic stream

150,000 transactions split by time: the earliest 60% train, the next 20% choose the threshold, and these numbers come from the latest 20%, which no choice has seen ([ADR 0007](docs/adr/0007-validation-split-for-the-threshold.md)). Reproducible with `python training/generate_training_data.py && python training/train_model.py`.

| Metric (test period, threshold 0.578) | Value |
|---|---|
| PR-AUC | 0.9918 |
| Precision | 96.60% (validation 96.11%) |
| Recall | 96.60% (validation 97.30%) |

| Fraud pattern | Test examples | Recall |
|---|---|---|
| card_testing (bursts of tiny charges) | 1,772 | 100% |
| high_amount (R$5k to R$15k) | 185 | 97.3% |
| impossible_travel (charge far from home) | 190 | **64.2%**, the known weak spot (see [Limitations](#limitations)) |

The threshold is not 0.5 or the best-F1 point. Chosen on the validation period, it maximizes the mean recall across the three patterns while keeping precision at 95% or more, at most one false alarm per 20 alerts ([ADR 0004](docs/adr/0004-threshold-policy.md)). The best-F1 point would be driven by card testing, which is 83% of fraud rows.

![Precision-recall curve](docs/screenshots/pr_curve.png)

---

## Architecture

```
┌────────────┐     ┌────────────┐     ┌──────────────────────┐     ┌──────────────┐     ┌─────────────┐
│  Producer  │     │  Redpanda  │     │  Spark Structured     │     │    Delta     │     │  Streamlit  │
│ (Project 1)│ ──▶ │ + schema   │ ──▶ │  Streaming            │ ──▶ │  Predictions │ ──▶ │  Dashboard  │
│            │     │  registry  │     │ per-card state store  │     │ once per     │     │             │
│ card txns  │     │  topic:    │     │ + features + XGBoost  │     │ batch (txn)  │ ──▶ │  monitor.py │
│ + labels   │     │transactions│     │ (checkpointed)        │     │              │     │ P/R + PSI   │
└────────────┘     └────────────┘     └──────────────────────┘     └──────────────┘     └─────────────┘
                                                  ▲
                                                  │ loads once, not per batch
                                          ┌───────┴────────┐
                                          │ training/       │
                                          │ model.joblib     │
                                          │ (offline-trained)│
                                          └──────────────────┘
```

This job is an **independent second consumer** of Project 1's `transactions` topic — it doesn't modify or depend on Project 1's own Bronze/Gold pipeline running at the same time, only on the topic existing.

**Training** (`training/`): `generate_training_data.py` writes 150,000 transactions with the producer's own simulation logic ([ADR 0001](docs/adr/0001-synthetic-training-data.md)). `train_model.py` splits them by time into train, validation and test, builds features, trains XGBoost with class weights ([ADR 0005](docs/adr/0005-class-weights-and-pr-auc.md)), chooses the threshold on validation and saves the training distribution of the monitored features.

**Features** (`training/features.py`) are shared by training and the scoring job, and a unit test checks that both produce identical values ([ADR 0006](docs/adr/0006-shared-features-and-time-split.md)):

| Feature | Catches |
|---|---|
| `amount` | high_amount |
| `distance_km_from_home` | impossible_travel (three designs compared in [ADR 0002](docs/adr/0002-distance-feature.md)) |
| `tx_count_last_5min`, `time_since_last_tx` | card_testing bursts |
| `hour_of_day`, `category` | general behaviour |

**Serving** (`scoring/score_stream.py`, [ADR 0008](docs/adr/0008-spark-state-and-idempotent-delta-sink.md)): a second, independent consumer of the `transactions` topic.

1. Reads the schema registry's wire format (and plain JSON), keeping each message's partition and offset.
2. `applyInPandasWithState` keyed by card keeps the transaction times of the last five minutes and the last transaction time in Spark's state store, checkpointed with the Kafka offsets. A restart resumes with the same history; cards are spread across workers by key; idle cards expire after 24 hours.
3. Scores each micro-batch on the workers (`mapInPandas`) and appends it to the Delta table `data/predictions` with the batch id as Delta transaction version, so a batch replayed after a crash is skipped.

**Monitoring** (`scoring/monitor.py`, [ADR 0009](docs/adr/0009-model-monitor.md)): over the latest 2,000 predictions, precision and recall >= 90%, recall per pattern against its floor (a check fails only when the 95% Wilson interval lies wholly below the floor, so 8 of 10 caught is not an alarm while 40 of 100 is), and PSI < 0.25 for amount, distance from home and both velocity features against the training distribution. Exit code 1 and a webhook post (`ALERT_WEBHOOK_URL`) on failure.

---

## Dashboard

### Live precision/recall + probability distribution
![Overview](docs/screenshots/01-overview.png)

### Recall by fraud type — live vs. offline
![Recall by type](docs/screenshots/02-recall-by-type.png)

### Flagged transactions feed
![Alerts feed](docs/screenshots/03-alerts-feed.png)

---

## Running it locally

This pipeline spans two repos and the pieces must be started in the order below. The scoring job's Kafka source resolves partition offsets on startup, which fails outright (`UnknownTopicOrPartitionException`) if the `transactions` topic doesn't exist yet — and the topic isn't created until the producer publishes its first message. Starting the producer before the scoring job isn't a style preference; the reverse order was tested and fails.

### Prerequisites

- Docker Desktop installed and running
- Java 17 installed (`java -version` should report 17)
- **Windows only:** `C:\hadoop\bin\winutils.exe` and `C:\hadoop\bin\hadoop.dll` present. Get them from the community `cdarlint/winutils` repo — use the **raw.githubusercontent.com** URL, not a `github.com/.../raw/...` link (the latter can silently return an HTML page instead of the binary). A patch-version mismatch with the Hadoop version Spark resolves at runtime (e.g. binaries from `hadoop-3.3.5` against a Spark build pulling `hadoop-client-runtime:3.3.4`) is fine. `winutils.exe` needs the Microsoft Visual C++ 2010 runtime: if running `C:\hadoop\bin\winutils.exe ls C:\hadoop` fails, install the "Microsoft Visual C++ 2010 Redistributable (x64)" (for example `choco install vcredist2010`); without it Spark cannot create its checkpoint folders.
- A local clone of [`realtime-fraud-streaming`](https://github.com/DiegoTDDD/realtime-fraud-streaming) (Project 1) as a sibling directory — this repo reuses its Redpanda broker and producer, not a copy of them.

### Steps

**1. Set up this repo's environment**
```bash
conda create -n fraud-ml python=3.11 -y
conda activate fraud-ml
pip install -r requirements.txt
```

**2. Set up Project 1's environment** (separate env, its own `requirements.txt` — it needs `confluent-kafka` and `faker`, which this repo's model/serving code doesn't)
```bash
cd ../realtime-fraud-streaming
conda create -n fraud python=3.11 -y
conda activate fraud
pip install -r requirements.txt
```

**3. Start Redpanda and register the event schema** (still in the Project 1 repo, `fraud` env)
```bash
docker compose up -d redpanda
python contract/registry.py register
```

**4. Train the model** — **this repo** (not the Project 1 repo), `fraud-ml` env. One-time, or whenever retraining; doesn't need Redpanda running:
```bash
cd ../realtime-fraud-detection-ml
conda activate fraud-ml
python training/generate_training_data.py
python training/train_model.py
```

**5. Start the producer** — **terminal 1**, Project 1 repo, `fraud` env. This is the step that creates the `transactions` topic if it doesn't already exist (e.g. after a container restart with no persistent volume):
```bash
cd ../realtime-fraud-streaming
conda activate fraud
python producer/producer.py
```
Leave it running. Wait for the first `sent=... frauds=...` line before moving on — that confirms the topic exists.

**6. Start the scoring job** — **terminal 2**, this repo, `fraud-ml` env:
```bash
conda activate fraud-ml
python scoring/score_stream.py
```
`startingOffsets: earliest` means it reprocesses the full topic history on first run, so expect one large initial batch before it settles into small continuous ones. Stopping and starting it again resumes from `data/_checkpoints/predictions` with every card's history intact.

**Optional: check the model.** After five minutes of stream (the velocity windows need that long to fill), `python scoring/monitor.py` prints precision, recall, recall per pattern and drift, and exits with 1 if any check fails. Set `ALERT_WEBHOOK_URL` to have failures posted to a webhook (Slack, Discord, Teams).

**7. Launch the dashboard** — **terminal 3**, this repo, `fraud-ml` env:
```bash
conda activate fraud-ml
streamlit run dashboard/app.py
```

Open `http://localhost:8501`.

### Checking the topic exists

`docker exec redpanda rpk topic list` shows what topics currently exist on the broker. If `transactions` isn't there — common after a host reboot, since Project 1's Redpanda container doesn't use a persistent volume by default — step 6 will fail. Go back to step 5 and confirm the producer has logged at least one `sent=... frauds=...` line before retrying.

---

## Deploying the dashboard

Streamlit Community Cloud runs plain Python only — no Docker, no Spark, no local Redpanda broker — so the deployed dashboard can't run the live scoring pipeline itself. It reads a small, versioned sample instead, the same pattern Project 1 uses for its own deployed dashboard.

**One-time, before deploying:**

1. Run the full local pipeline for a while (producer + scoring job) so `data/predictions/` has a reasonable amount of data.
2. Export a sample:
   ```bash
   python scoring/export_sample.py
   ```
   This writes `data/predictions_sample/predictions_sample.parquet`: the latest 8,000 transactions, contiguous in time. Keeping every alert and sampling the rest would drop missed frauds more often than caught ones and overstate the live recall. Unlike `data/predictions/`, this sample file is **not** gitignored — it's meant to be committed.
3. Commit and push it:
   ```bash
   git add data/predictions_sample/predictions_sample.parquet
   git commit -m "Add dashboard sample for deployment"
   git push
   ```

**Deploying:**

1. On [share.streamlit.io](https://share.streamlit.io), create a new app from this repo, branch `master`, main file path `dashboard/app.py`.
2. Set the app's dependency file to `dashboard/requirements.txt` (not the root `requirements.txt` — that one includes `pyspark` and `xgboost`, which the dashboard itself never imports and which would slow the build for no reason).
3. Deploy. `dashboard/app.py` finds no Delta table in `data/predictions/` in the cloud environment and falls back to the committed sample, so local and deployed runs use the same code.

The deployed dashboard will show a caption noting it's reading the versioned sample rather than a live pipeline, exactly as Project 1's does.

---

## Design decisions

| Decision | Why |
|---|---|
| [Synthetic training data from the producer's logic](docs/adr/0001-synthetic-training-data.md) | The live stream had only 189 fraud examples. This data is reproducible and matches the stream's distribution |
| [`distance_km_from_home` for impossible travel](docs/adr/0002-distance-feature.md) | The best of three measured designs (0.65 recall versus 0.59 to 0.65 and 0.62) |
| [Spark state store and idempotent Delta sink](docs/adr/0008-spark-state-and-idempotent-delta-sink.md) | State checkpointed with the offsets survives restarts and spreads across workers; Delta transaction versions stop duplicate writes. Replaces the in-process dict of ADR 0003 |
| [Mean recall across patterns under a 95% precision floor](docs/adr/0004-threshold-policy.md) | Best F1 lets the most frequent pattern hide a rare one |
| [Class weights, PR-AUC](docs/adr/0005-class-weights-and-pr-auc.md) | Resampling would break the time-based velocity features. Accuracy is meaningless at 7.5% fraud |
| [Shared feature module, time split, home cities from training rows](docs/adr/0006-shared-features-and-time-split.md) | Removes the training/serving skew and the test-set leak found in review |
| [Threshold on a validation period](docs/adr/0007-validation-split-for-the-threshold.md) | The reported numbers come from rows no choice has seen |
| [Monitor with written thresholds](docs/adr/0009-model-monitor.md) | A degraded model raises an alert instead of waiting for someone to open the dashboard |
| [Benchmark on real card transactions](docs/adr/0010-real-data-benchmark.md) | Synthetic scores only show the model finds the generator's patterns; the real set shows what the recipe does on real fraud |

What the project shows:

- **Applied ML on imbalanced data** — class weights (not resampling) for a ~7.5% fraud rate, PR-AUC as the primary metric, a documented threshold-selection strategy (macro-recall across fraud types under a precision floor, not a default 0.5 or aggregate F1)
- **Feature engineering with a falsifiable process** — three designs for the hardest fraud pattern measured side by side, with the two rejected ones documented alongside the reasoning ([ADR 0002](docs/adr/0002-distance-feature.md))
- **Streaming ML serving** — a trained model scoring Spark Structured Streaming micro-batches on the workers, with feature parity between training and serving enforced by tests
- **Stateful, exactly-once streaming** — per-card state in Spark's state store and an idempotent Delta sink, proved by a Spark test that restarts the query and by a CI run that kills the job with SIGKILL and finds one prediction per Kafka message
- **Model monitoring** — precision, recall, recall per pattern and PSI drift against thresholds, with exit code and webhook
- **Real-world Windows/Spark debugging** — resolved five distinct infrastructure failures end-to-end (missing Hadoop native binaries, a non-persistent Kafka topic, Python worker spawn failures, schema-inference errors on null columns, tools missing from an already-open shell's PATH), each with a root-cause explanation; the Windows check now runs the README steps on every relevant change
- **ML-aware dashboarding** — live precision/recall (not just volume), because Project 1's injected ground-truth labels make this rare "self-grading" view possible

---

## Limitations

- **impossible_travel recall is 64.2%.** About 13.5% of legitimate transactions also happen away from the card's home city, and the test set has only 190 examples of this pattern (about ±7 points of uncertainty). Closing the gap needs signal the stream does not carry, such as travel history or device location.
- **The streaming model is trained on synthetic data.** Its fraud patterns are simple and fixed, so card-testing recall of 100% will not carry over. On real transactions the same recipe reaches a PR-AUC of 0.78 (see [Results](#on-real-card-transactions)), but without the per-card features, which are tested only on synthetic data.
- **Labels arrive with each event.** The producer supplies them; real labels come weeks later from chargebacks, so the quality checks would lag the drift checks.
- **No scheduled retraining.** The monitor raises the alarm; retraining is a manual run of `train_model.py`.

More in the [model card](docs/model_card.md#limitations).

---

## Project layout

```
realtime-fraud-detection-ml/
├── training/
│   ├── generate_training_data.py   # reproducible batch data (reuses the producer's fraud logic)
│   ├── features.py                 # feature engineering shared by training and serving
│   ├── evaluation.py               # time split, threshold policy, recall per pattern
│   ├── train_model.py              # trains XGBoost and writes the artifacts below
│   ├── model.joblib                # model + feature list + threshold (gitignored)
│   ├── card_home_city.json         # home-city map, used unchanged at serving time
│   ├── metrics.json                # offline evaluation results (validation and test)
│   └── reference_distribution.json # training distribution of the monitored features (PSI)
├── scoring/
│   ├── score_stream.py             # Kafka -> per-card state -> XGBoost -> Delta
│   ├── velocity_state.py           # the per-card state function (applyInPandasWithState)
│   ├── monitor.py                  # live precision, recall, per-pattern recall and drift
│   └── export_sample.py            # small versioned sample for the deployed dashboard
├── scripts/build_case_study.py      # writes docs/case_study.pdf from training/metrics.json
├── dashboard/
│   ├── app.py                      # Streamlit model-quality dashboard
│   └── requirements.txt            # light dependencies for the deployed dashboard
├── tests/                          # pytest: features, state, monitor, threshold policy, training; Spark tests (-m spark)
├── scripts/exploration/            # one-off script used to inspect the first Bronze data
├── data/
│   ├── training_raw.parquet        # generated training set (gitignored)
│   ├── predictions/                # Delta table of scored transactions (gitignored)
│   ├── predictions_sample/         # small sample for the deployed dashboard (committed)
│   └── _checkpoints/               # Spark streaming checkpoints (gitignored)
├── docs/
│   ├── model_card.md
│   ├── adr/                        # architecture decision records
│   ├── screenshots/
│   └── case_study.pdf              # rebuilt by scripts/build_case_study.py
├── .github/                        # CI: tests, pipeline, Windows, dashboard, security, app health
├── pyproject.toml                  # project metadata, pytest and ruff settings
├── requirements.txt                # full pipeline
└── requirements-test.txt           # light set for the unit tests
```

---

## Notes on the data

The streaming model's training data is synthetic, generated with the producer's exact simulation logic in batch rather than by running the real-time producer for hours. Live scoring runs against the real Kafka stream. The producer's ground-truth fraud labels make live precision and recall possible on the dashboard; most real fraud dashboards cannot show this, because they have no oracle to check predictions against in real time.

## Automated checks

- **Tests** (`tests.yml`) run on every push and pull request: `ruff` (including type hints on every training and scoring function, and no `print` outside scripts) and the unit tests, which cover the features, the per-card state function against the batch features (including the window and 24-hour edges), the monitor's rules and webhook, the threshold policy (including a case where best F1 would drop a rare pattern), the three-way time split, home cities learned from training rows only, the data generator's fraud patterns, the real-data benchmark's rules and a small end-to-end training run.
- **Real-data check** (`real-data-check.yml`) downloads the real card-fraud set (checksum-pinned), reruns `training/real_benchmark.py` and fails if any number in `training/real_benchmark.json` moves. On changes to the recipe and every Monday.
- **Pipeline check** (`pipeline-check.yml`) runs the 3 Spark tests (state across a restart equals the batch features; a replayed Delta write adds nothing; the wire-format parser), trains the model, starts Redpanda, registers the schema and runs the producer from `realtime-fraud-streaming`, runs the scoring job, kills it with SIGKILL mid-stream and restarts it, lets it catch up, then requires one prediction per Kafka message (no gaps, no duplicates), runs the monitor on the live predictions and opens the dashboard.
- **Windows check** (`windows-check.yml`) runs the README steps on Windows with conda, a schema registry and the Hadoop binaries Spark needs there.
- **Security audit** (`security-audit.yml`) audits every `requirements*.txt` with `pip-audit` whenever dependencies change and every Monday. It fails only when a vulnerable package has a fixed version available.
- **App health** (`app-health.yml`) opens the [live app](https://realtime-fraud-detection-ml.streamlit.app) in a real browser after each push and on an hourly schedule. GitHub runs that schedule irregularly, so the portfolio's [demos-awake](https://github.com/DiegoTDDD/diegotddd.github.io/blob/main/.github/workflows/demos-awake.yml) loop also opens it about every 5.5 hours (waking it if it was asleep, so a visitor never meets the sleep screen Streamlit shows after 12 hours without a visit) and fails if the app shows an error.
