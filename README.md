# Order Book Imbalance → Mid-Price Movement Prediction (`lob_ml`)

Reproducible Python research pipeline for short-horizon mid-price direction classification (`DOWN`, `FLAT`, `UP`) on historical NASDAQ LOBSTER limit order book data. Built as a leakage-safe ML companion to a C++ order book simulator and event-driven backtester.

> **Research Scope:** Directional classification on historical ITCH snapshots only. Accuracy and macro F1 do not account for queue position, adverse selection, fees, or execution latency and are not claims of trading profitability.

---

## Results Overview (`AAPL`, `2012-06-21`, 10 Levels)

Evaluated on `400,391` raw events (`09:30:00–16:00:00`, `16,062` duplicate-timestamp rows preserved) with strictly chronological purged splits (`TRAIN: 60%`, `VALID: 20%`, `TEST: 20%`).

### Primary Horizon (`H = 20` events, `n_test = 80,059`)

| Model | Feature Set | VALID Macro F1 | TEST Macro F1 | TEST Bal Acc | TEST Accuracy | $\Delta$ Macro F1 vs Majority (pp) |
|---|---|---:|---:|---:|---:|---:|
| `majority` (`DummyClassifier`) | `full` | 0.1922 | 0.1972 | 0.3333 | 0.4199 | +0.00 |
| `logistic_imbalance_only` | `imbalance_only` | 0.3636 | 0.3836 | 0.3875 | 0.4000 | +18.65 |
| `logistic_full` | `full` | 0.4141 | 0.4340 | 0.4403 | 0.4546 | +23.68 |
| `boosting` (`HistGradientBoosting`) | `full` | 0.4224 | **0.4431** | **0.4429** | **0.4754** | **+24.59** |
| `mlp` (PyTorch `64→32→3`) | `full` | **0.4250** | 0.4294 | 0.4340 | 0.4635 | +23.23 |

### Multi-Horizon Sensitivity (`TEST` Macro F1 across `H = 10, 20, 50`)

| Horizon | Majority | Logistic (`imbalance_only`) | Logistic (`full`) | HistGradientBoosting | PyTorch MLP | Full-Feature Gain (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| `H = 10` | 0.1852 | 0.3833 | 0.4185 | **0.4494** | 0.4384 | +3.52 |
| `H = 20` | 0.1972 | 0.3836 | 0.4340 | **0.4431** | 0.4294 | +5.04 |
| `H = 50` | 0.2206 | 0.3353 | 0.4197 | **0.4291** | 0.4266 | +8.44 |

Key takeaways:
- Static depth imbalance alone loses signal as the horizon lengthens (`0.3833` at `H=10` → `0.3353` at `H=50`), while adding spread, depth, microprice, lagged returns, volatility, and trailing trade VWAP/imbalance adds `+3.52` to `+8.44` pp macro F1.
- `HistGradientBoostingClassifier` performs best across all three horizons on the held-out test segment; the MLP slightly edges it on `H=20` validation (`0.4250` vs `0.4224`) but exhibits slightly higher late-session test variance.
- Most errors fall on `FLAT` boundaries (`FLAT` F1 on `H=20` test: `0.2787–0.3208`), and model performance drops in the final test quartile approaching market close (`15:20–16:00`).

![Test Model Comparison](reports/figures/model_comparison_test.png)
![Test Confusion Matrices](reports/figures/confusion_matrices_test.png)
![Test Error Diagnostics](reports/figures/error_diagnostics_test.png)

---

## Anti-Leakage & Numerical Design

- **Message-to-book alignment:** LOBSTER row $i$ in `message.csv` is paired strictly by row index with snapshot $i$ in `orderbook.csv`. Simultaneous timestamps are preserved via `event_index` without re-sorting or deduplication.
- **Exact integer target math:** Labels use `mid2_raw[i] = ask_price_1[i] + bid_price_1[i]` in `int64` units ($10^{-4}$ USD) to eliminate floating-point equality drift around `FLAT`.
- **Segment & halt isolation:** Type-7 status records (`-1` halt, `0` quoting-only, `1` resume) and crossed/locked top-of-book states increment `segment_id`. Neither rolling feature windows nor `H`-event label shifts cross segment gaps.
- **Purged chronological splits:** Labels are computed on contiguous raw indices before dropping warm-up (`99` events) or invalid rows. Split bounds ($b_1 = \lfloor 0.6n \rfloor$, $b_2 = \lfloor 0.8n \rfloor$) enforce `label_end_index < b_k`, purging overlapping boundary rows (`max(train.label_end_index) < min(valid.event_index)`).
- **Train-only preprocessing:** `StandardScaler`, inverse-frequency class weights, and spread-quartile diagnostic edges are fit strictly on `TRAIN`.

---

## Setup & Reproduction

```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps --no-build-isolation
python -m pytest -v
```

```bash
# Linux / WSL
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps --no-build-isolation
python -m pytest -v
```

### Running on LOBSTER Data

Raw LOBSTER files are excluded from this repository. Download the official **AAPL 10-level** sample from [LOBSTER Data Samples](https://php.lobsterdata.com/info/DataSamples.php) (`DataStructure.php` for schema) and extract it under `data/raw/AAPL_<YYYY-MM-DD>/`:

```bash
# 1. Validate schema, alignment, halts, and quote ordering
python -m lob_ml.cli validate --config configs/default.yaml \
  --message-path data/raw/AAPL_2012-06-21/AAPL_2012-06-21_34200000_57600000_message_10.csv \
  --orderbook-path data/raw/AAPL_2012-06-21/AAPL_2012-06-21_34200000_57600000_orderbook_10.csv

# 2. Run the H=20 pipeline (or pass --horizon 10 / --horizon 50)
python -m lob_ml.cli run --config configs/default.yaml \
  --message-path data/raw/AAPL_2012-06-21/AAPL_2012-06-21_34200000_57600000_message_10.csv \
  --orderbook-path data/raw/AAPL_2012-06-21/AAPL_2012-06-21_34200000_57600000_orderbook_10.csv
```

### Synthetic Smoke Test (No External Data Required)

```bash
python scripts/make_synthetic_fixture.py --output-dir tests/fixtures --rows 3600 --depth 10
python -m lob_ml.cli run --config configs/synthetic_smoke.yaml --synthetic --quick
```

---

## Package Layout

```text
configs/                    YAML experiment definitions
reports/
  experiment_summary.md     Verified multi-horizon findings & failure analysis
  figures/                  Aggregate evaluation plots (no raw event data)
scripts/
  make_synthetic_fixture.py Deterministic synthetic LOBSTER CSV generator
src/lob_ml/
  config.py                 Config parsing & invariant checks
  data.py                   LOBSTER ingestion, halt state machine & data quality audit
  labels.py                 Exact int64 horizon labels & segment boundary guards
  features.py               Vectorized trailing causal features & allowlists
  split.py                  Purged chronological partitioning & overlap assertions
  models.py                 Majority, LogisticRegression & HistGradientBoosting
  neural.py                 PyTorch MLP, train-only scaler & early stopping
  evaluate.py               Metrics, confusion matrices, diagnostics & plots
  experiment.py             Run orchestration & artifact serialization
  cli.py                    `validate` and `run` CLI entrypoints
tests/                      16 unit and end-to-end tests (`pytest`)
```
