# CTGAN Credit-Risk: Synthetic Data for Model Validation

End-to-end pipeline to generate **credit-risk synthetic data** with **CTGAN**, plus:
- **Fidelity**: KS tests, correlation similarity
- **Utility**: **TSTR** (Train Synthetic, Test Real) and **augmentation** vs. baseline
- **Privacy**: nearest-neighbor distances, membership-proxy AUC

> Single entry point: `CTGAN.py`. No notebooks required.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python CTGAN.py --csv data/sample_small.csv --target default