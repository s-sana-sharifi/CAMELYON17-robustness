# camelyon17-robustness

Code for looking at hospital-specific spurious correlations and distribution shift on CAMELYON17-WILDS.

## setup

```bash
pip install -e ".[dev]"
pytest
```

## Experiments

### Dataset audit

```bash
python -m scripts.run_dataset_audit --tar-path data/camelyon17_v1.0.tar --output-dir outputs/dataset_audit
```

### Hospital probe (H1, 5-fold patient CV)

```bash
python -m scripts.run_hospital_probe --config configs/hospital_probe.yaml
```

### Spurious correlation matrix (H2)

Expects pre-sampled per-fold CSVs in `results/h2_samples/` (`fold_<k>_rho_<val>_{train,val}.csv`), generated with `sample_with_center_tumor_alignment` in `src/experiments/spurious.py` on patient-disjoint train/val splits.

```bash
# quick test (1 fold, 1 epch)
python -m scripts.run_spurious_correlation --config configs/spurious_correlation.yaml --dry-run

# full run (20 models, resumes if stopped)
python -m scripts.run_spurious_correlation --config configs/spurious_correlation.yaml
```
