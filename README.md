# CTGAN Credit-Risk: Synthetic Data for Model Validation
Single-script pipeline (`CTGAN.py`) for CTGAN training + fidelity, TSTR, augmentation, and privacy checks.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python CTGAN.py --csv data/sample_small.csv --target default
