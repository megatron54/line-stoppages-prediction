# Ford Hackathon 2026 — Assembly Line Stoppage Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-02569B?logo=lightgbm&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Wrangling-150458?logo=pandas&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-Hackathon%20Project-lightgrey)

Predictive model that identifies vehicles at high risk of causing severe assembly-line stoppages (>5 min) **before** they enter production, built for the Ford Hackathon Valencia 2026 (Equipo 17 / Team 17).

## What it does

Given pre-production data about a vehicle (configuration, complexity, equipment options, position in the production sequence), the model estimates the probability that it will trigger a severe line stoppage. This turns a reactive maintenance process into a proactive, risk-ranked prioritization system.

## Problem

In an assembly plant with 8 lines and ~180 operations per vehicle:
- 50,000+ stoppages recorded over 42 production days
- 6.5% of stoppages account for **86% of total downtime**
- The challenge: predict which vehicles will cause severe stoppages using only data available before production

> **Note on data:** the raw hackathon dataset (`Hackaton Ford 2026/*.csv`) is proprietary to the challenge organizers and is **not included in this repository** (see `.gitignore`). This repo contains only the analysis code, generated report, and documentation. Vehicle/line identifiers referenced anywhere in this repo are anonymized indices provided by the challenge dataset, not real Ford plant or product identifiers.

## Approach

1. **Rigorous feature engineering** — 60 features without data leakage (vehicle complexity, BOM/equipment, sequence position, line state, temporal patterns)
2. **Model comparison** — Logistic Regression, Random Forest, and LightGBM, selecting the best by cross-validated AUC
3. **Isotonic calibration** — calibrated probabilities suitable for risk ranking, not just classification
4. **Operational focus** — designed as a prioritization system, not a binary oracle

## Results

- **AUC 0.89** (5-fold cross-validation: 0.877 ± 0.005)
- Alerting the **top 30% risk vehicles** captures **~85% of severe stoppages**
- 3x efficiency improvement vs. uniform resource distribution

## Key Insights

- The 8 lines have similar overall stoppage rates (40–42%), but 3 lines concentrate 72% of severe downtime
- Night shift doesn't generate more stoppages, but each one lasts ~4x longer (fewer staff = longer resolution)
- Tool failures are consequences, not causes (81% occur after the stoppage starts)
- The plant is optimized for a specific vehicle profile; atypical vehicles reach 48% stoppage rate vs. 33% for standard configurations

## Tech Stack

- **Language:** Python 3
- **Modeling:** LightGBM, scikit-learn (Logistic Regression, Random Forest, isotonic calibration)
- **Data processing:** pandas, NumPy
- **Visualization:** matplotlib, seaborn
- **Reporting:** self-contained HTML dashboard (embedded base64 charts) + Jupyter notebook, generated programmatically via `nbformat`

## How to Run

The pipeline expects the hackathon dataset (not included, see note above) laid out as CSV files under a local `Hackaton Ford 2026/` folder, with `concerns.csv`, `stoppages.csv`, `features.csv`, `operations.csv`, and `tools.csv`.

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm nbformat

# Run the full pipeline (EDA -> feature engineering -> modeling -> report generation)
python src/run_final.py
```

This generates:
- `presentacion_equipo17.html` — a self-contained, corporate-styled report with all figures, tables, and metrics embedded
- `equipo17_notebook_stoppages.ipynb` — an equivalent Jupyter notebook

Pre-generated outputs (from the original hackathon run) are already available under `entregables/`.

## Repository Structure

```
├── src/                 # Main prediction pipeline (run_final.py)
├── entregables/         # Final notebook, documentation, presentation, figures
├── enunciado/           # Challenge description (public brief)
└── README.md
```

## Team

Equipo 17 — Ford Hackathon Valencia 2026

## Autor

**Miguel Serra Ferrando** — Telecommunications Engineer
[GitHub](https://github.com/megatron54) · [LinkedIn](https://www.linkedin.com/in/miguel-serra-ferrando) · [Email](mailto:miguel.serra.ferrando@gmail.com)
