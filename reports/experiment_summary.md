# Research Report — Order Book Imbalance → Mid-Price Movement Prediction

**Run ID:** `20261214T171719Z_aapl_h20_a33dc091`  
**Status:** Primary `H=20` real-data experiment complete (AAPL, `2012-06-21`).

## 1. Research Questions
1. Does displayed order book imbalance predict next-`H`-event mid-price direction better than a train-only majority baseline on a held-out chronological segment?
2. Does adding spread, depth, microprice, lagged returns, volatility, and trailing trade VWAP/imbalance improve over imbalance alone?
3. Do `HistGradientBoostingClassifier` and a compact PyTorch MLP outperform multinomial logistic regression under identical chronological splits?
4. Where do errors cluster (`DOWN <-> UP` reversals vs `FLAT` boundaries, spread quartiles, chronological test blocks)?

## 2. Dataset Provenance
- **Source:** Official LOBSTER NASDAQ TotalView-ITCH sample (`AAPL_2012-06-21_34200000_57600000_{message,orderbook}_10.csv`)
- **Ticker / Date / Session / Depth:** `AAPL` / `2012-06-21` / `34200.004s–57599.913s` (`09:30:00–16:00:00`) / `10` levels
- **Raw / Usable / Eligible Rows:** `400,391` / `400,391` (`0` excluded, `1` segment, `16,062` duplicate-timestamp rows preserved) / `400,272` after warm-up (`99` events) and tail (`20` events)
- **Purged Split (`TRAIN / VALID / TEST`):** `240,115` (`[99..240213]`) / `80,058` (`[240234..320291]`) / `80,059` (`[320312..400370]`), with `20` purged rows at each internal boundary (`max_train_end=240233 < 240234`, `max_valid_end=320311 < 320312`)
- **Test Class Counts:** `DOWN=33,617` (`41.99%`), `FLAT=16,968` (`21.19%`), `UP=29,474` (`36.82%`)

## 3. Experimental Protocol
- **Target:** Exact `int64` `mid2_raw[i+20] - mid2_raw[i]` within contiguous segments (`threshold2_raw=0`: `0=DOWN`, `1=FLAT`, `2=UP`).
- **Train-Only Preprocessing:** `StandardScaler` and inverse-frequency class balancing fit on `TRAIN` only (`seed=42`, `device=cpu`, `0` convergence warnings).
- **MLP Early Stopping:** Stopped at epoch 5; best validation macro F1 (`0.4250`) checkpoint selected at epoch 1.

## 4. Measured Results (`runs/20261214T171719Z_aapl_h20_a33dc091`)

| Split | Model | Feature Set | Accuracy | Macro F1 | Balanced Acc | Log Loss | Delta Macro F1 vs Maj (pp) |
|---|---|---|---:|---:|---:|---:|---:|
| VALID | `majority` | `full` | 0.4051 | 0.1922 | 0.3333 | 21.4430 | +0.00 |
| VALID | `logistic_imbalance_only` | `imbalance_only` | 0.3821 | 0.3636 | 0.3646 | 1.0941 | +17.14 |
| VALID | `logistic_full` | `full` | 0.4230 | 0.4141 | 0.4196 | 1.0789 | +22.19 |
| VALID | `boosting` | `full` | 0.4342 | 0.4224 | 0.4258 | 1.0629 | +23.02 |
| VALID | `mlp` | `full` | 0.4381 | 0.4250 | 0.4299 | 1.0709 | +23.29 |
| TEST | `majority` | `full` | 0.4199 | 0.1972 | 0.3333 | 20.9088 | +0.00 |
| TEST | `logistic_imbalance_only` | `imbalance_only` | 0.4000 | 0.3836 | 0.3875 | 1.0892 | +18.65 |
| TEST | `logistic_full` | `full` | 0.4546 | 0.4340 | 0.4403 | 1.0602 | +23.68 |
| TEST | `boosting` | `full` | 0.4754 | 0.4431 | 0.4429 | 1.0330 | +24.59 |
| TEST | `mlp` | `full` | 0.4635 | 0.4294 | 0.4340 | 1.0481 | +23.23 |

### Multi-Horizon Sensitivity (`AAPL`, `2012-06-21`, `TEST` Split)

| Horizon | Run ID | Majority Macro F1 | Logistic (`imb_only`) | Logistic (`full`) | HistGB (`full`) | MLP (`full`) | Full vs Imb Gain (pp) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `10` | `20261214T172918Z_aapl_h10_c167bc4c` | 0.1852 | 0.3833 | 0.4185 | **0.4494** | 0.4384 | +3.52 |
| `20` | `20261214T171719Z_aapl_h20_a33dc091` | 0.1972 | 0.3836 | 0.4340 | **0.4431** | 0.4294 | +5.04 |
| `50` | `20261214T173042Z_aapl_h50_8fdfe0d4` | 0.2206 | 0.3353 | 0.4197 | **0.4291** | 0.4266 | +8.44 |

### Feature Ablation (`logistic_imbalance_only` vs `logistic_full`)
- **VALID:** Macro F1 `0.3636 -> 0.4141` (`+5.05` pp); Balanced Acc `0.3646 -> 0.4196` (`+5.51` pp).
- **TEST:** Macro F1 `0.3836 -> 0.4340` (`+5.04` pp); Balanced Acc `0.3875 -> 0.4403` (`+5.28` pp).

### Test Error & Failure Diagnostics
- **`DOWN <-> UP` vs `FLAT` Boundary Errors (`TEST`, `n=80,059`):**
  - `logistic_imbalance_only`: `48,039` errors (`19,173` `DOWN<->UP`, `28,866` `FLAT`-boundary, `0.4165` non-FLAT acc)
  - `logistic_full`: `43,665` errors (`15,479` `DOWN<->UP`, `28,186` `FLAT`-boundary, `0.4713` non-FLAT acc)
  - `boosting`: `41,999` errors (`17,772` `DOWN<->UP`, `24,227` `FLAT`-boundary, `0.5291` non-FLAT acc)
  - `mlp`: `42,953` errors (`17,250` `DOWN<->UP`, `25,703` `FLAT`-boundary, `0.5042` non-FLAT acc)
- **Chronological Drift (4 TEST quartiles):** Performance degrades into the late-day Block 4 (`boosting` macro F1: `0.4528`, `0.4688`, `0.4364`, `0.3928`; `logistic_full`: `0.4531`, `0.4613`, `0.4112`, `0.4072`).
- **Train-Quantile Spread Buckets (`spread_bps`):** `logistic_imbalance_only` degrades on wider spreads (`0.3859` in `<=2.211` bps down to `0.3118` in `(3.753, 15.672]` bps), whereas `full` models gain macro F1 in wider spreads (`logistic_full`: `0.4131 -> 0.4737`; `boosting`: `0.4236 -> 0.4681`; `mlp`: `0.4151 -> 0.4888`).

## 5. Limitations & Next Experiments
- Single-day within-session sample (`AAPL`, `2012-06-21`); no cross-day or cross-ticker generalization is demonstrated.
- `FLAT` remains difficult to separate (`TEST` `FLAT` F1: `0.2787`–`0.3208`), and class-weighted training lowers probability calibration (`log_loss` reflects balanced loss weighting).
- Directional classification accuracy ignores queue position, fees, adverse selection, and latency; no profitability claims are made.
- **Next experiments:** Run `H=10` and `H=50` horizon sensitivity diagnostics with the same partition boundaries, and evaluate a second ticker/day (e.g., MSFT).
