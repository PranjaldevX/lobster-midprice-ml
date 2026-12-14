# Architecture & Design — `lob_ml`

Technical architecture, data contracts, numerical invariants, and evaluation protocol for the LOBSTER mid-price direction pipeline.

---

## 1. Design Principles

This architecture enforces four core invariants across data ingestion, feature engineering, splitting, and evaluation:

1. **Zero Look-Ahead Leakage by Construction:** Raw events retain their original `0 .. n-1` `event_index`. Labels (`label_end_index = i + H`) are computed on contiguous valid segments *before* dropping warm-up or invalid rows, and chronological splits purge any sample whose `label_end_index` crosses a partition boundary.
2. **Exact Fixed-Point Label Arithmetic:** Raw LOBSTER prices (`int64`, USD $\times 10{,}000$) are preserved for `mid2_raw = ask_price_1 + bid_price_1` so target classes (`DOWN=0`, `FLAT=1`, `UP=2`) never suffer floating-point rounding drift.
3. **Train-Only Preprocessing & Model Selection:** `StandardScaler`, class weights, and spread-bucket quantile thresholds are fit strictly on `TRAIN`. `VALID` governs hyperparameters, early stopping, and feature-set ablation; `TEST` is evaluated once after settings are frozen.
4. **Minimal, Modular Research Codebase:** Pure Python + NumPy/pandas + scikit-learn + PyTorch + matplotlib + PyYAML, driven by an `argparse` CLI with no databases, web servers, or hidden state.
5. **Strict Provenance & Reproducibility:** Every run writes an isolated timestamped directory under `runs/` with resolved config, SHA-256 dataset hashes, software versions, `data_quality.json`, `split_audit.json`, `feature_schema.json`, serialized models, and metrics.

---

## 2. Repository Layout

The SRS shows `orderbook-ml/` as an illustrative root. Unless a nested folder is preferred, files will be placed directly at the workspace root (`Mid-Price/`):

```text
Mid-Price/
├── README.md
├── SRS.md                          # Project specification (if stored in repo)
├── DESIGN.md                       # This technical design document
├── pyproject.toml                  # Editable package metadata (`lob_ml`) & pytest config
├── requirements.txt                # Direct unpinned/minimal runtime dependencies
├── requirements-lock.txt           # `pip freeze` lock captured after env setup
├── .gitignore                      # Ignores .venv/, data/raw/*, data/processed/*, runs/, *.pt, *.joblib
├── configs/
│   ├── default.yaml                # Primary AAPL 10-level, H=20 configuration
│   └── synthetic_smoke.yaml        # Small-window config for synthetic fixture smoke tests
├── data/
│   ├── raw/.gitkeep                # User-downloaded LOBSTER folders: data/raw/<TICKER>_<YYYY-MM-DD>/
│   └── processed/.gitkeep          # Optional hash-keyed local cache
├── scripts/
│   └── make_synthetic_fixture.py   # Deterministic synthetic LOBSTER pair generator for testing
├── src/
│   └── lob_ml/
│       ├── __init__.py
│       ├── cli.py                  # argparse entrypoints: validate, run
│       ├── config.py               # YAML loading, overrides, validation dataclasses
│       ├── data.py                 # LOBSTER CSV parsing, alignment, book/halt validation, segmentation
│       ├── features.py             # Trailing causal feature engineering & allowlisted feature sets
│       ├── labels.py               # Fixed-point int64 horizon labels & segment-boundary exclusion
│       ├── split.py                # Purged chronological split + leakage invariant assertions
│       ├── models.py               # Majority, LogisticRegression, HistGradientBoosting wrappers
│       ├── neural.py               # PyTorch MLP, train-only scaler, early stopping, checkpointing
│       ├── evaluate.py             # Metrics, confusion matrices, failure diagnostics, matplotlib plots
│       ├── experiment.py           # End-to-end orchestration, manifest & artifact persistence
│       └── utils.py                # Determinism seeds, SHA-256 hashing, JSON/YAML I/O, logging
├── tests/
│   ├── fixtures/                   # Small deterministic CSV fixtures (synthetic only)
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_labels.py
│   ├── test_split.py
│   ├── test_models.py
│   └── test_end_to_end.py
├── reports/
│   └── experiment_summary.md       # Honest research report template / recorded findings
└── runs/                           # Gitignored; unique per-run output bundles
```

---

## 3. End-to-End Pipeline & Data Flow

```mermaid
flowchart TD
    A["Raw LOBSTER CSVs<br/>(message.csv + orderbook.csv)"] --> B["data.load_lobster()<br/>Row count, width, dtype & alignment checks"]
    B --> C["data.validate_and_segment()<br/>Book ordering, dummy prices, halt state machine"]
    C --> D["data_quality.json"]
    C --> E["labels.build_labels()<br/>Within-segment exact int64 mid2_raw[i+H] - mid2_raw[i]"]
    C --> F["features.build_features()<br/>Within-segment trailing windows (<= i)"]
    E --> G["Join on original event_index<br/>Drop tail H rows, invalid rows, & warm-up rows"]
    F --> G
    G --> H["split.chronological_split()<br/>Purged bounds on raw n: TRAIN | VALID | TEST"]
    H --> I["split_audit.json"]
    H --> J["models.py & neural.py<br/>Fit Majority, Logistic (full & imb_only), HGB, MLP on TRAIN"]
    J --> K["evaluate.py<br/>Select/compare on VALID; frozen once on TEST"]
    K --> L["Run Bundle: metrics.csv/json, plots/, summary.md, models/"]
```

### Critical Ordering Invariant

Labels **must** be computed against the raw contiguous segment indices *before* dropping warm-up rows or bad intermediate feature rows:
- Event $i$ looks forward to $i + H$ in the **original recorded event stream** (within the same continuous `segment_id`).
- If row $i + k$ ($0 < k < H$) had an unusable feature (e.g., zero depth on one side) but remained a valid continuous market state, row $i + k$ is dropped as a prediction *origin* later, **not** spliced out before computing $i + H$.
- Conversely, if a halt or invalid/crossed top-of-book breaks market continuity at $i + k$, `segment_id` increments after the gap, so event $i$ has no valid target in the same segment and is excluded.

---

## 4. Data Ingestion, Validation & Segmentation (`data.py`)

### 4.1 Input Schemas & Memory Types

| File | Column | Dtype | Notes |
|---|---|---|---|
| `message.csv` | `time_seconds` | `float64` | Seconds since midnight; monotonic non-decreasing (`diff >= 0`) |
| `message.csv` | `event_type` | `int8` | Allowed set `{1, 2, 3, 4, 5, 6, 7}` |
| `message.csv` | `order_id` | `int64` | Reference ID (may exceed `int32`) |
| `message.csv` | `size` | `int64` | Shares (`>= 0`; must be `> 0` for eligible executions) |
| `message.csv` | `price_raw` | `int64` | USD $\times 10{,}000$ (may be `-1, 0, 1` for `event_type == 7`) |
| `message.csv` | `direction` | `int8` | `+1` resting buy, `-1` resting sell (allow `0` only on special status/cross if present; audit) |
| `orderbook.csv` | `ask_price_k`, `bid_price_k` | `int64` | $k = 1 \dots K$; `4*K` columns total (`40` for $K=10$). Sentinel dummies: `+9999999999` (ask), `-9999999999` (bid) |
| `orderbook.csv` | `ask_size_k`, `bid_size_k` | `int64` | Shares (`>= 0`); `0` indicates empty level |

### 4.2 Alignment & Schema Checks (Fail-Fast)

1. Verify both files exist and are non-empty.
2. Inspect first-line column counts before full parsing (`message.csv == 6`, `orderbook.csv == 4 * depth`). Reject malformed widths with line number context.
3. Load with explicit `dtype` maps (`int64` for all prices/sizes/IDs, `float64` for `time_seconds`) to prevent silent `int32` overflow or float coercion.
4. Assert `len(message_df) == len(orderbook_df)`.
5. Assign `event_index = np.arange(n, dtype=np.int64)` immediately. **Never** sort by `time_seconds` or deduplicate equal timestamps.
6. Fail fast on:
   - `NaN` / malformed numeric entries
   - Decreasing timestamps (`time_seconds[i] < time_seconds[i-1]`)
   - Unsupported `event_type` outside `{1..7}`
   - Negative `size` (`< 0`)

### 4.3 Halt State Machine & Book Validity (`validate_and_segment`)

```mermaid
stateDiagram-v2
    [*] --> Active : Initial assumption (unless first event is halt)
    Active --> Halted : event_type == 7 and price_raw == -1
    Halted --> Halted : event_type == 7 and price_raw == 0 (quoting-only)
    Halted --> Active : event_type == 7 and price_raw == 1 (increment segment_id)
```

Row usability rules per event $i$:
1. **Status / Halt rows:**
   - `event_type == 7`:
     - `price_raw == -1`: enter `is_halted = True`; row is unusable.
     - `price_raw == 0`: quoting-only status while halted (does **not** resume trading); row is unusable.
     - `price_raw == 1`: resume trading (`is_halted = False`); row itself is a status record (unusable for feature/target), and the **next** usable trading state starts a new `segment_id`.
     - Any other `price_raw` on `event_type == 7`: raise `DataValidationError` with `event_index`.
   - Any row occurring while `is_halted == True` is marked `halt_excluded` and unusable.
2. **Top-of-book validity (level 1):**
   - Valid level 1 requires: `bid_price_1 > 0`, `ask_price_1 > 0`, `bid_price_1 > -9999999999`, `ask_price_1 < 9999999999`, `bid_size_1 > 0`, `ask_size_1 > 0`, and `ask_price_1 > bid_price_1`.
   - Locked (`ask_price_1 == bid_price_1`), crossed (`ask_price_1 < bid_price_1`), or one-sided/dummy top-of-book rows are flagged (`invalid_tob`, `crossed_or_locked`) and marked unusable — **never** imputed.
3. **Deeper book ordering (`k = 2 .. K`):**
   - A level is **empty** if `size == 0` or price equals its dummy sentinel (`ask >= 9999999999`, `bid <= -9999999999`). Empty levels contribute `0` shares and are ignored in price-ordering checks.
   - Non-empty bid prices across levels must be descending (`bid_price_k < bid_price_{k-1}` or `<=`? Checked strictly `bid_k < bid_{k-1}`; if violated, flag `invalid_book_order` and mark row unusable). Non-empty ask prices must be ascending (`ask_k > ask_{k-1}`).
4. **Segment continuity:**
   - Maintain a boolean `is_eligible_state[i]`: `True` iff not status row, not halted, and book ordering + top-of-book are valid.
   - `segment_id` increments whenever `is_eligible_state` transitions from `False` to `True` (so any halt or invalid quote gap creates a boundary that neither features nor labels may cross).
5. **Execution data audit:**
   - For `event_type in {4, 5}`, check `price_raw > 0`, `size > 0`, and `direction in {-1, 1}`. Invalid execution rows are logged in `data_quality.json` and excluded from execution VWAP/imbalance accumulators.
   - `event_type == 6` (cross/auction) remains in the stream if book is valid, but is excluded from continuous-trade VWAP/imbalance.

### 4.4 `data_quality.json` Contract

Records:
- `raw_rows`, `usable_rows`, `post_label_rows`, `post_feature_rows`
- `session_start_seconds`, `session_end_seconds`
- `event_type_counts` (`1..7`)
- `invalid_counts_by_reason` (`status_row`, `halted`, `invalid_tob`, `crossed_or_locked`, `invalid_book_order`, `invalid_execution`)
- `dummy_level_counts` (per level $1..K$ bid/ask)
- `duplicate_timestamp_rows`
- `segment_count` and `segments` list (`segment_id`, `start_index`, `end_index`, `row_count`)
- Fail-fast threshold: abort if `usable_rows == 0` or below minimum required for `max(warm_up + H)`.

---

## 5. Label Formulation (`labels.py`)

Computed per `segment_id` over contiguous `is_eligible_state == True` rows (where `event_index` is contiguous `idx, idx+1, ...` inside the segment):

```python
mid2_raw = ask_price_1 + bid_price_1          # int64 exact sum (USD * 20,000)
future_mid2 = mid2_raw.shift(-horizon_events) # strictly within same segment_id
future_idx  = event_index.shift(-horizon_events)
delta2 = future_mid2 - mid2_raw
```

Target mapping (stored as `int64`, invalid/tail rows dropped before casting):
- `delta2 < -threshold2_raw` $\rightarrow$ `0` (`DOWN`)
- `delta2 >  threshold2_raw` $\rightarrow$ `2` (`UP`)
- Otherwise (`|delta2| <= threshold2_raw`) $\rightarrow$ `1` (`FLAT`)

Outputs per labeled row:
- `target` (`int64` in `{0, 1, 2}`)
- `label_end_index` (`int64` equal to `event_index + H`, verified against `future_idx`)
- `mid2_raw` (`int64`, retained strictly as a non-feature diagnostic column)

**Invariants asserted in code:**
- `label_end_index == event_index + horizon_events` for every surviving row.
- Last `H` rows of every segment have `NaN` `future_idx` and are removed (never labeled `FLAT`).

---

## 6. Causal Feature Engineering (`features.py`)

All features are computed **per continuous `segment_id`** using vectorized NumPy/pandas trailing operations up to and including event $i$. Dummy levels (`size == 0` or dummy prices) contribute `0` to depth sums $B_K, A_K$.

### 6.1 Feature Allowlist (`full` ordered schema)

Let $b_i = \text{bid\_price\_1}[i] / 10{,}000$, $a_i = \text{ask\_price\_1}[i] / 10{,}000$, $m_i = (a_i + b_i)/2$, $s_i = a_i - b_i$, $q_i^b = \text{bid\_size\_1}[i]$, $q_i^a = \text{ask\_size\_1}[i]$.

| # | Feature Name | Formula & Edge-Case Policy |
|---|---|---|
| 1 | `imbalance_1` | $(B_1 - A_1) / (B_1 + A_1)$; if $B_1 + A_1 == 0 \rightarrow \text{NaN}$ (dropped) |
| 2 | `imbalance_5` | $(B_5 - A_5) / (B_5 + A_5)$; if $B_5 + A_5 == 0 \rightarrow \text{NaN}$ |
| 3 | `imbalance_10` | $(B_{10} - A_{10}) / (B_{10} + A_{10})$; if $B_{10} + A_{10} == 0 \rightarrow \text{NaN}$ |
| 4 | `spread_bps` | $10{,}000 \times s_i / m_i$ |
| 5 | `log_depth_bid_1` | $\ln(1 + B_1)$ |
| 6 | `log_depth_ask_1` | $\ln(1 + A_1)$ |
| 7 | `log_depth_bid_10` | $\ln(1 + B_{10})$ |
| 8 | `log_depth_ask_10` | $\ln(1 + A_{10})$ |
| 9 | `microprice_offset_bps` | $\text{microprice}_i = \frac{a_i q_i^b + b_i q_i^a}{q_i^b + q_i^a}$; $10{,}000 \times (\text{microprice}_i - m_i) / m_i$ |
| 10 | `return_1_bps` | $10{,}000 \times (m_i / m_{i-1} - 1)$ (exact via `mid2_raw[i] / mid2_raw[i-1] - 1`) |
| 11 | `return_10_bps` | $10{,}000 \times (m_i / m_{i-10} - 1)$ |
| 12 | `return_50_bps` | $10{,}000 \times (m_i / m_{i-50} - 1)$ |
| 13 | `volatility_50_bps` | Trailing sample std (`ddof=1`) of `return_1_bps` over window 50 (`min_periods=50`) |
| 14 | `vwap_offset_bps_100` | Trailing 100-event window $[i-99, i]$ on valid types `{4, 5}`: $\text{VWAP} = \frac{\sum p_{\text{usd}} \cdot v}{\sum v}$; $10{,}000 \times (\text{VWAP} - m_i)/m_i$. If $\sum v == 0$ on a complete 100-event window $\rightarrow 0.0$ |
| 15 | `has_trade_100` | `1.0` if trailing 100-event window has $\sum v > 0$, else `0.0` |
| 16 | `trade_volume_log_100` | $\ln(1 + \sum v)$ over trailing 100-event window |
| 17 | `signed_trade_imbalance_100` | $\frac{\sum (-\text{direction}) \cdot v}{\sum v}$ over trailing 100-event window; `0.0` if $\sum v == 0$ |

### 6.2 Feature Sets & Warm-Up Policy

- **`imbalance_only`**: `["imbalance_1", "imbalance_5", "imbalance_10"]`
- **`full`**: all 17 columns above in exact declared order (adapted if config specifies different `imbalance_levels`, `return_lags`, `volatility_window`, or `trade_window`, while rejecting invalid depth requests like level 10 on a 5-level file).
- **Warm-up:** Within each segment, a row is valid only when `seg_pos >= max(max(return_lags) + volatility_window_offset, trade_window - 1)` — specifically with defaults (`lags=[1,10,50]`, `vol=50`, `trade_window=100`), `return_1_bps` begins at `seg_pos=1`, `volatility_50_bps` is complete at `seg_pos=50`, `return_50_bps` at `seg_pos=50`, and `trade_window=100` is complete at `seg_pos=99`. Thus all rows with `seg_pos < 99` are dropped cleanly across **both** `imbalance_only` and `full` so both feature sets share the exact same eligible observation mask.
- **Metadata columns** (`ticker`, `date`, `segment_id`, `event_index`, `time_seconds`, `label_end_index`, `target`, `mid2_raw`) are stored alongside features in the table, and `get_feature_columns(set_name, config)` enforces a strict allowlist when extracting `X` as `float64` (or `float32` for PyTorch) and asserting `np.isfinite(X).all()`.

---

## 7. Purged Chronological Split (`split.py`)

Given raw input length $n$ (number of rows in the original paired files before any filtering):

$$b_1 = \lfloor \text{train\_fraction} \cdot n \rfloor, \quad b_2 = \lfloor (\text{train\_fraction} + \text{validation\_fraction}) \cdot n \rfloor$$

With default fractions `(0.60, 0.20, 0.20)`:
- `TRAIN`: `(event_index < b1) & (label_end_index < b1)`
- `VALID`: `(b1 <= event_index) & (event_index < b2) & (label_end_index < b2)`
- `TEST`: `(b2 <= event_index) & (event_index < n) & (label_end_index < n)`

### Mandatory Split Audit Assertions (`split_audit.json`)

1. Non-empty partitions (`len(train) > 0`, `len(valid) > 0`, `len(test) > 0`).
2. Strict chronological & label-purge inequalities:
   - `train["label_end_index"].max() < valid["event_index"].min()`
   - `valid["label_end_index"].max() < test["event_index"].min()`
3. Disjoint `event_index` sets across `TRAIN`, `VALID`, `TEST`.
4. All 3 classes `{0, 1, 2}` present in `TRAIN`, `VALID`, and `TEST` (unless an explicit non-default flag allows diagnostic run with absent-class disclosure; default fails fast with actionable class counts).
5. Record purged row counts (`b1 - 1` boundary exclusions, `b2 - 1` boundary exclusions, `n - 1` tail exclusions), time ranges (`min`/`max` `time_seconds`), `event_index` ranges, and per-split class distributions.

---

## 8. Models & Training Contracts (`models.py`, `neural.py`)

All models implement a unified interface returning a `ModelPredictions` dataclass:
- `y_pred`: `np.ndarray[int64]` shape `(m,)` in `{0, 1, 2}`
- `y_proba`: `Optional[np.ndarray[float64]]` shape `(m, 3)` in exact column order `[DOWN (0), FLAT (1), UP (2)]`, rows summing to `1.0`

| Model ID | Feature Set | Implementation & Hyperparameters (Defaults) | Class Balancing (`balance_learned_models: true`) |
|---|---|---|---|
| `majority` | `full` (ignored) | `DummyClassifier(strategy="most_frequent")` fit on `TRAIN` | None (predicts majority train class) |
| `logistic_imbalance_only` | `imbalance_only` | `Pipeline([StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42, class_weight="balanced")])` | `class_weight="balanced"` (train-only) |
| `logistic_full` | `full` | Same pipeline on all 17 features; capture any `ConvergenceWarning` in run log/metrics metadata | `class_weight="balanced"` (train-only) |
| `boosting` | `full` | `HistGradientBoostingClassifier(loss="log_loss", learning_rate=0.10, max_iter=100, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0, early_stopping=False, random_state=42)` | `compute_sample_weight("balanced", y_train)` passed to `fit(..., sample_weight=...)` (avoids sklearn version differences) |
| `mlp` | `full` | `StandardScaler` fit on `TRAIN` only $\rightarrow$ `Linear(d, 64) -> ReLU -> Dropout(0.10) -> Linear(64, 32) -> ReLU -> Dropout(0.10) -> Linear(32, 3)` | `CrossEntropyLoss(weight=w)` where $w_c = \frac{n_{\text{train}}}{3 \cdot \text{count}_c}$ (matches sklearn balanced weights) |

### 8.1 PyTorch MLP Training & Checkpointing (`neural.py`)

- **Determinism:** `torch.manual_seed(seed)`, `num_workers=0`, CPU by default (`--device cuda` checks `torch.cuda.is_available()` and fails clearly or logs explicit fallback per config).
- **Optimization:** `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=512`, `max_epochs=20`, `DataLoader(..., shuffle=True)` for `TRAIN` only (`shuffle=False` for `VALID`/`TEST`).
- **Early Stopping & Reload:**
  - After each epoch, run `model.eval()` with `torch.no_grad()` on `VALID` to compute validation loss and validation `macro_f1`.
  - Track best `valid_macro_f1` with `patience=4` and `min_delta=1e-4`. Strictly greater by `> min_delta` updates checkpoint (`state_dict`); ties retain the earliest epoch.
  - Reload best `state_dict` from `models/mlp_state.pt` before evaluating `VALID` (final) and `TEST`.
  - Persist `mlp_state.pt` (`state_dict` only, never pickled model class), `mlp_scaler.joblib`, `mlp_config.json` (input dim, hidden dims, dropout, feature names, class map, best epoch), and `mlp_history.csv`.

---

## 9. Evaluation, Failure Diagnostics & Plots (`evaluate.py`)

### 9.1 Metrics Computed per `(split, model_id)`

- `accuracy`, `macro_f1`, `balanced_accuracy`
- Per-class (`DOWN=0`, `FLAT=1`, `UP=2`): `precision`, `recall`, `f1`, `support`, `predicted_count` via `classification_report(..., labels=[0, 1, 2], zero_division=0)`
- `macro_f1_delta_vs_majority` and `balanced_acc_delta_vs_majority` (absolute percentage-point difference)
- `log_loss` (when `y_proba` is valid; labeled clearly as weighted-model probabilities when class weights are active)
- Raw and row-normalized $3 \times 3$ confusion matrix in fixed `[DOWN, FLAT, UP]` order
- Convergence/warning flags and train/inference elapsed wall-clock seconds

### 9.2 Failure & Diagnostic Analysis

1. **Directional vs. Flat Error Breakdown:** Separate severe polarity reversals (`DOWN <-> UP`) from boundary errors (`FLAT <-> {DOWN, UP}`).
2. **Non-FLAT Subset Diagnostic:** Report recall/accuracy specifically on true non-FLAT (`y in {0, 2}`) events as a diagnostic (clearly separated from primary 3-class metrics).
3. **Chronological Test Blocks:** Split `TEST` into 4 contiguous chronological quartiles and compute `macro_f1` and error rate per block to detect intraday regime drift.
4. **Spread Buckets (Train-Derived Quantiles):** Compute spread quartile edges (`spread_bps`) on `TRAIN` only, bin `TEST` observations using those frozen edges, and report support + error rate + macro F1 per bucket.
5. **Ablation:** Compare `logistic_imbalance_only` vs `logistic_full` on identical rows (primary comparison on `VALID`; frozen report on `TEST`).

### 9.3 Generated Plots (`plots/*.png`)

All titles explicitly embed `{ticker} | {date} | H={horizon} | {split}` (and `[SYNTHETIC]` prefix when `synthetic: true`):
1. `class_distribution.png` — Class proportions & counts across `TRAIN`, `VALID`, `TEST`
2. `model_comparison_valid.png` & `model_comparison_test.png` — Grouped bar chart of `macro_f1` and `balanced_accuracy` across all models
3. `confusion_matrices_<split>.png` — Side-by-side row-normalized $3 \times 3$ heatmaps for learned models + baseline
4. `mlp_learning_curve.png` — Train/valid loss and valid `macro_f1` vs epoch with best-epoch marker
5. `error_diagnostics_test.png` — Error rate by spread quartile and chronological test quartile

---

## 10. Configuration & CLI Interface (`config.py`, `cli.py`, `experiment.py`)

### 10.1 CLI Commands

- `python -m lob_ml.cli validate --config configs/default.yaml [--ticker ...] [--date ...] [--message-path ...] [--orderbook-path ...] [--synthetic]`
  - Loads and validates LOBSTER inputs, produces `data_quality.json` in a validation run folder (or stdout summary + output dir), exits `0` on valid or nonzero with actionable message on failure.
- `python -m lob_ml.cli run --config configs/default.yaml [--horizon 10|20|50] [--threshold2-raw 0] [--device cpu|cuda] [--quick] [--synthetic]`
  - Runs the full pipeline: config resolve $\rightarrow$ ingest & validate $\rightarrow$ labels & causal features $\rightarrow$ purged split & audit $\rightarrow$ train all models $\rightarrow$ evaluate `VALID` & frozen `TEST` $\rightarrow$ generate plots & `summary.md`.
  - `--quick`: caps `epochs=3` and optionally truncates to a contiguous prefix of raw rows (still enforcing full segment/label/purge invariants) and tags `manifest.json` + `summary.md` as `QUICK_SMOKE`.
  - `--synthetic`: requires explicit flag or `data.synthetic: true`; never silently falls back from missing real data to synthetic data.

### 10.2 Run Output Directory (`runs/<YYYYMMDDTHHMMSSZ>_<ticker>_h<H>_<hash8>/`)

```text
runs/20261214T153000Z_aapl_h20_a1b2c3d4/
├── config_resolved.yaml
├── manifest.json             # SHA-256 of raw CSVs, ticker, date, seed, git status, pkg versions, device, quick/synthetic flags
├── data_quality.json
├── split_audit.json
├── feature_schema.json
├── metrics.csv
├── metrics.json
├── diagnostics.json          # Spread-bucket, chronological block, DOWN<->UP errors, ablation
├── mlp_history.csv
├── predictions_test.csv      # Optional via config.output.save_predictions
├── summary.md                # Auto-generated Markdown research summary from actual artifacts
├── run.log
├── models/
│   ├── majority.joblib
│   ├── logistic_imbalance_only.joblib
│   ├── logistic_full.joblib
│   ├── boosting.joblib
│   ├── mlp_state.pt
│   ├── mlp_scaler.joblib
│   └── mlp_config.json
└── plots/
```

---

## 11. Verification & Test Matrix (`tests/`)

| Test File | Test Cases Covered (Mapping SRS §11) |
|---|---|
| `test_data.py` | Paired row alignment with duplicate timestamps; wrong CSV column count / mismatched row count fail-fast; dummy price `+9999999999`/`-9999999999` handling; `int64` large prices & `order_id` without overflow; invalid/crossed/locked top-of-book exclusion; halt `-1` / quoting-only `0` / resume `1` segmentation; unexpected status code error |
| `test_features.py` | Hand-calculated §4.3 example (`bid=100.00 x 300`, `ask=100.02 x 100` $\rightarrow$ `imbalance_1=0.5`, `spread_bps`, `microprice_offset_bps`); multi-level imbalance sums ignoring dummy levels; execution VWAP (`100@100 + 300@102 -> 101.50`) excluding limit orders & cross trades (type 6); aggressor sign (`type 4/5`, resting `-1` $\rightarrow$ `+1`); no-trade complete window (`offset=0, imb=0, has_trade=0`); warm-up dropping; **future-mutation invariance test** (mutating row $k > i$ leaves all features at $\le i$ bit-identical) |
| `test_labels.py` | Exact `int64` `UP`/`FLAT`/`DOWN` mapping & `threshold2_raw` boundaries; tail `H` rows dropped (never `FLAT`); no cross-segment label shifting across halts |
| `test_split.py` | Exact $n=1000, H=20$ purge boundaries (`train.max_end < 600 <= valid.min_idx`, `valid.max_end < 800 <= test.min_idx`); disjoint `event_index` sets; `StandardScaler` isolation (mutating `TEST` leaves scaler mean/var & `TRAIN` outputs unchanged); missing-class fail-fast diagnostic |
| `test_models.py` | Majority/Logistic/Boosting/MLP unified output shapes, `[0,1,2]` class IDs, probability row sums $\approx 1.0$; MLP finite loss, deterministic seed, early-stop checkpoint save & reload matching `eval()` predictions |
| `test_end_to_end.py` | Synthetic fixture generator + CLI `validate` and `run --synthetic` producing full artifact tree (`manifest.json`, `split_audit.json`, `metrics.csv`, `plots/`, `summary.md`) explicitly marked synthetic; `evaluation` metric unit test against known manual confusion matrix |
