# camelyon17-robustness
[![Vibe score](https://isvibecoded.com/api/badge?repo=s-sana-sharifi/CAMELYON17-robustness)](https://isvibecoded.com/s-sana-sharifi/CAMELYON17-robustness)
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

```bash
# quick test (1 fold, 1 epch)
python -m scripts.run_spurious_correlation --config configs/spurious_correlation.yaml --dry-run

# full run (20 models, resumes if stopped)
python -m scripts.run_spurious_correlation --config configs/spurious_correlation.yaml
```
