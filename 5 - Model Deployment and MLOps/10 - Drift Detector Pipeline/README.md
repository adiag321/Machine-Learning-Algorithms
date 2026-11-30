# Drift Detector — Build Your Own Data & Concept Drift Detector

A fully self-contained, modular drift detection pipeline for **binary classification** datasets.  
Provide a reference (training) CSV and a current (production) CSV — the pipeline auto-detects column types and runs 5 statistical tests to detect both **data drift** and **concept drift**.

---

## 📦 File Structure

```
drift_detector/
├── config.py              ← All thresholds & paths (edit this)
├── detector.py            ← 5 drift detection functions (KS, Chi², PSI, JS, DDM)
├── pipeline.py            ← DriftPipeline orchestrator class
├── report.py              ← Terminal summary, HTML report, plots, CSV/JSON export
├── logger.py              ← Self-contained logging setup
├── utils.py               ← Data loading & column-type auto-detection
├── run_drift_detection.py ← CLI entry point (run this)
└── drift_reports/         ← All outputs written here (auto-created)
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn
```

### 2. Run in Demo Mode (no data needed)

```bash
cd "5 - Model Deployment and MLOps/05 - Drift Detection and Handling/drift_detector"
python run_drift_detection.py
```

Demo mode automatically:
- Loads the **Telco Churn** dataset
- Splits it 80% reference / 20% current
- Injects synthetic drift (feature shifts + label flips)
- Runs all 5 drift tests and generates the full report

### 3. Run with Your Own Data

```bash
python run_drift_detection.py \
    --reference path/to/training_data.csv \
    --current   path/to/production_data.csv \
    --target    Churn
```

### 4. With Time-Series Trend Analysis

```bash
python run_drift_detection.py \
    --reference path/to/training_data.csv \
    --current   path/to/production_data.csv \
    --target    Churn \
    --timestamp date_column \
    --output    ./my_reports
```

---

## ⚙️ Configuration (`config.py`)

Edit `config.py` to customise paths and thresholds:

```python
REFERENCE_DATA_PATH = "path/to/reference.csv"
CURRENT_DATA_PATH   = "path/to/current.csv"  # "" = demo mode
TARGET_COLUMN       = "Churn"

# Drift thresholds (standard defaults)
KS_P_THRESHOLD          = 0.05    # KS Test p-value
CHI2_P_THRESHOLD        = 0.05    # Chi-Squared p-value
PSI_WARNING_THRESHOLD   = 0.10    # PSI warning
PSI_CRITICAL_THRESHOLD  = 0.20    # PSI critical
JS_DIVERGENCE_THRESHOLD = 0.10    # JS divergence
DDM_WARNING_LEVEL       = 2.0     # σ above reference error rate
DDM_ALERT_LEVEL         = 3.0     # σ above reference error rate
```

---

## 🧪 Drift Detection Methods

| # | Method | Feature Type | What It Detects |
|---|--------|-------------|----------------|
| 1 | **KS Test** | Numeric | Distributional shift (CDF-based) |
| 2 | **Chi-Squared** | Categorical | Category proportion changes |
| 3 | **PSI** | Numeric | Population stability (industry standard) |
| 4 | **JS Divergence** | Both | Symmetric distribution distance |
| 5 | **DDM** | Labels + Predictions | Concept drift via error rate change |

### Severity Levels

| Severity | Meaning |
|----------|---------|
| ✅ Stable | No significant drift detected |
| ⚠️ Warning | Marginal drift — monitor closely |
| 🔴 Critical | Strong drift — retraining recommended |

---

## 📊 Outputs

All outputs are written to `drift_reports/` (or your custom `--output` directory):

| File | Description |
|------|-------------|
| `drift_report_YYYYMMDD_HHMMSS.html` | Self-contained HTML with embedded plots |
| `drift_report_YYYYMMDD_HHMMSS.csv` | Flat table of per-feature scores |
| `drift_report_YYYYMMDD_HHMMSS.json` | Full nested results as JSON |
| `drift_*.png` | Distribution comparison plots per feature |
| `drift_trend.png` | Drift trend over time batches (if timestamp col set) |
| `drift_detector.log` | Full debug log |

---

## 🐍 Programmatic Usage

```python
from drift_detector.pipeline import DriftPipeline

pipeline = DriftPipeline(
    reference_path="data/train.csv",
    current_path="data/production.csv",
    target_col="Churn",
)
summary = pipeline.run()

# Access results
print(summary["overall_severity"])         # "stable" | "warning" | "critical"
print(summary["multivariate"])             # drifted % + severity
print(summary["features"]["tenure"])       # per-feature test results
print(summary["concept_drift"]["z_score"]) # DDM z-score
```

### Use Individual Detection Functions

```python
import pandas as pd
from drift_detector.detector import ks_test, psi_test, chi2_test, js_divergence, ddm_concept_drift

ref = pd.Series([1.2, 3.4, 2.1, 4.5, ...])
cur = pd.Series([5.1, 6.2, 7.3, 8.4, ...])

print(ks_test(ref, cur))
print(psi_test(ref, cur))
print(js_divergence(ref, cur))
```

---

## 📋 CLI Arguments

| Argument | Short | Description |
|----------|-------|-------------|
| `--reference` | `-r` | Path to reference CSV |
| `--current` | `-c` | Path to current CSV (empty = demo mode) |
| `--target` | `-t` | Target column name |
| `--timestamp` | | Date column for batch trend analysis |
| `--output` | `-o` | Output directory for reports |

---

## 🔗 Related MLOps Modules

- [`../Drift detection and handling.py`](../Drift%20detection%20and%20handling.py) — Earlier monolithic drift implementation (preserved)
- [`../../06 - Logging/Logger.py`](../../06%20-%20Logging/Logger.py) — Logging patterns reference
- [`../../03 - MLFlow/`](../../03%20-%20MLFlow/) — Experiment tracking (can log drift scores to MLFlow)
