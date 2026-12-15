# calibration-ece-cli

Pure-Python probability calibration auditor and post-hoc temperature scaling CLI (`cal-ece`) for binary and multiclass classifiers.

`cal-ece` reads CSV or JSONL files containing ground-truth labels alongside predicted probabilities or raw logits, computes calibration error metrics, decomposes the Brier score into reliability, resolution, and uncertainty, fits optimal temperature scaling via golden-section search, and renders ASCII and SVG reliability diagrams. It has zero runtime dependencies outside the Python 3.10+ standard library.

## Capabilities

- **Input formats:** Binary and multiclass predictions in CSV or JSONL (or stdin `-`), accepting calibrated/uncalibrated probabilities or raw logits.
- **Calibration error metrics:** Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Root Mean Square Calibration Error (RMSCE), and per-class One-vs-Rest / Classwise ECE.
- **Binning strategies:** Equal-width (uniform intervals on `[0, 1]`) and equal-mass (adaptive quantile bins with balanced sample counts).
- **Proper scoring rules:** Log-loss (negative log-likelihood, computed directly in log-softmax space when logits are present) and exact Brier score with Murphy (1973) reliability, resolution, uncertainty, and within-bin decomposition.
- **Post-hoc temperature scaling:** 1D golden-section search in log-temperature space (`tau = ln(T)`) minimizing NLL while preserving argmax predictions, with optional export of calibrated probabilities.
- **Reliability diagrams:** Pure 7-bit ASCII terminal plots with aligned confidence histograms, and self-contained publication-ready SVG charts (single model or before/after comparison overlay).
- **CI quality gates:** Non-zero exit code (`2`) when ECE, MCE, Brier score, or log-loss exceeds configured thresholds.

## Architecture

```text
  CSV / JSONL / stdin
  (labels + probs or logits)
             |
             v
  +-----------------------+
  |   cal_ece.io          |  Schema detection, simplex validation,
  |   load_dataset()      |  numerically stable sigmoid / softmax
  +-----------------------+
             |
             +---------------------------+
             v                           v
  +-----------------------+   +---------------------------+
  |   cal_ece.metrics     |   |   cal_ece.temperature     |
  |   - equal-width/mass  |   |   - log-T golden-section  |
  |   - ECE / MCE / RMSCE |   |   - NLL minimization      |
  |   - Murphy Brier      |   |   - calibrated export     |
  |   - Log-loss (NLL)    |   +---------------------------+
  +-----------------------+               |
             |                            |
             +-------------+--------------+
                           v
             +---------------------------+
             |   cal_ece.diagrams &      |
             |   cal_ece.report          |
             |   - Text / JSON reports   |
             |   - ASCII & SVG plots     |
             |   - CI threshold gates    |
             +---------------------------+
```

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/amanhammadK/calibration-ece-cli.git
```

Or install in editable mode for local development:

```bash
git clone https://github.com/amanhammadK/calibration-ece-cli.git
cd calibration-ece-cli
pip install -e ".[dev]"
```

## Input Schemas

`cal-ece` auto-detects binary and multiclass layouts across CSV and JSONL:

- **Binary CSV (probabilities):** `label,prob` (accepts `0`/`1` or `true`/`false` labels)
- **Binary CSV (logits):** `label,logit`
- **Multiclass CSV (probabilities):** `label,prob_cat,prob_dog,prob_bird` (integer indices or string class names)
- **Multiclass CSV (logits):** `label,logit_cat,logit_dog,logit_bird`
- **JSONL (binary scalar):** `{"label": 1, "prob": 0.87}` or `{"label": 0, "logit": -1.4}`
- **JSONL (multiclass list or dict):** `{"label": "cat", "probs": {"cat": 0.7, "dog": 0.2, "bird": 0.1}}` or `{"label": 2, "logits": [-0.4, 0.3, 2.1]}`

Use `--label-col`, `--prob-cols`, `--logit-cols`, or `--normalize` to override auto-detection on custom headers.

## Usage Examples

### 1. Audit calibration metrics and render an ASCII reliability diagram

```bash
cal-ece audit predictions.csv --bins 10 --binning equal-width --diagram
```

Sample output:

```text
Calibration Audit: predictions.csv
==================================
Samples: 500 | Classes: 2 (binary) | Eval: positive-class | Binning: equal-width (10 bins)

Core Metrics
------------
  Accuracy (top-1):   0.812000
  Mean confidence:    0.514200
  ECE:                0.084310
  MCE:                0.172400
  RMSCE:              0.098120
  Log-loss (NLL):     0.542890

Brier Score Decomposition (Murphy 1973)
---------------------------------------
  Brier score:        0.156420
  Reliability:        0.009628  (lower is better)
  Resolution:         0.103104  (higher is better)
  Uncertainty:        0.249896
  Within-bin term:    +0.000000

Reliability Diagram (binary, positive-class, equal-width, 10 bins)
ECE=0.0843  MCE=0.1724  Brier=0.1564  LogLoss=0.5429  N=500
      +--------------------------------------------------+
 1.00 |                                                . |
      |                                            .  :O |
      |                                        .    :    |
 0.75 |                                    .    O        |
      |                                .        :        |
      |                            .       O             |
 0.50 |                        .                         |
      |                    .   O                         |
      |                .  |                              |
 0.25 |            .  O                                  |
      |        .  |                                      |
      |    .  O                                          |
 0.00 | .                                                |
      +--------------------------------------------------+
       0.00        0.25       0.50       0.75        1.00
                   Mean Predicted Probability
Legend: . ideal (y=x)  O bin accuracy  * on-diagonal  : overconfident  | underconfident
```

### 2. Fit post-hoc temperature scaling and export calibrated predictions

```bash
cal-ece scale val_logits.jsonl --output val_calibrated.jsonl --svg scaling_comparison.svg
```

Sample output:

```text
Temperature Scaling: val_logits.jsonl
=====================================
Optimal temperature T: 2.341820 (iterations=37, converged, bracket=[0.05, 20.0])

  Metric                  Before       After        Delta
  -------------------------------------------------------
  Log-loss (NLL)        0.618420    0.471905    -0.146515
  ECE                   0.112840    0.023150    -0.089690
  MCE                   0.241000    0.061200    -0.179800
  Brier score           0.184310    0.148920    -0.035390

Wrote calibrated predictions to val_calibrated.jsonl
Saved before/after SVG reliability diagram to scaling_comparison.svg
```

### 3. Enforce calibration thresholds in CI

```bash
cal-ece audit eval_preds.csv --binning equal-mass --max-ece 0.05 --max-brier 0.18 --json
```

Exit codes:

- `0`: Audit completed and all thresholds passed.
- `1`: Input, schema, or runtime error.
- `2`: One or more threshold gates (`--max-ece`, `--max-mce`, `--max-brier`, `--max-log-loss`) were exceeded.

### 4. Compare multiple models side-by-side

```bash
cal-ece compare baseline.csv calibrated.csv --bins 10 --svg comparison.svg
```

## Subcommand and Flag Reference

| Subcommand | Purpose | Key Flags |
| --- | --- | --- |
| `audit <input>` | Compute ECE, MCE, RMSCE, Brier decomposition, and log-loss | `--bins`, `--binning`, `--eval-mode`, `--json`, `--diagram`, `--svg`, `--no-bins`, `--max-ece`, `--max-mce`, `--max-brier`, `--max-log-loss` |
| `scale <input>` | Fit optimal temperature `T` via golden-section search on NLL | `--t-min`, `--t-max`, `--tol`, `--max-iter`, `-o/--output`, `--output-format`, `--json`, `--diagram`, `--svg` |
| `diagram <input>` | Render an ASCII and/or SVG reliability diagram | `--bins`, `--binning`, `--width`, `--height`, `--no-histogram`, `--svg`, `--ascii`, `--title` |
| `compare <a b ...>` | Compare calibration metrics across two or more prediction files | `--bins`, `--binning`, `--eval-mode`, `--json`, `--svg`, `--title` |

Common input flags accepted by all subcommands: `--format {csv,jsonl}`, `--label-col NAME`, `--prob-cols COL1,COL2,...`, `--logit-cols COL1,COL2,...`, and `--normalize`.

## Python API

```python
from cal_ece import evaluate_calibration, fit_temperature_scaling, load_dataset

dataset = load_dataset("val_logits.jsonl")
report = evaluate_calibration(dataset, n_bins=15, binning="equal-mass")
print(f"ECE={report.ece:.4f}, Brier={report.brier.brier_score:.4f}")

scaled = fit_temperature_scaling(dataset)
print(f"Optimal T={scaled.temperature:.4f}, NLL {scaled.before_log_loss:.4f} -> {scaled.after_log_loss:.4f}")
```

## Development and Testing

```bash
ruff check src tests
ruff format --check src tests
pytest -q
```

## License

MIT License. See [LICENSE](LICENSE).
