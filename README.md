# Robust Medical Image Classification under Distribution Shift

Research project on hospital-specific spurious correlations, distribution shift, and robustness in **CAMELYON17-WILDS**.

## Setup

```bash
pip install -e ".[dev]"
pytest
```

## Running Reproducible Experiments

### 1. Dataset Audit
```bash
python -m scripts.run_dataset_audit --tar-path data/camelyon17_v1.0.tar --output-dir outputs/dataset_audit
```

### 2. Hospital Probe (H1, 5-Fold Patient-Grouped CV)
```bash
python -m scripts.run_hospital_probe --config configs/hospital_probe.yaml
```

### 3. Spurious Correlation ERM Matrix (H2)
```bash
# Quick 1-fold, 1-epoch smoke test
python -m scripts.run_spurious_correlation --config configs/spurious_correlation.yaml --dry-run

# Full 20-model, 80-evaluation matrix (resume-safe & deterministically seeded per cell)
python -m scripts.run_spurious_correlation --config configs/spurious_correlation.yaml
```
