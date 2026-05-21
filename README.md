# Ford Hackathon 2026 - Assembly Line Stoppage Prediction

Predictive model to identify vehicles at high risk of causing severe assembly line stoppages (>5 min) **before** they enter production.

## Problem

In an assembly plant with 8 lines and ~180 operations per vehicle:
- 50,000+ stoppages recorded over 42 production days
- 6.5% of stoppages account for **86% of total downtime**
- The challenge: predict which vehicles will cause severe stoppages using only pre-production data

## Approach

1. **Rigorous feature engineering** — 60 features without data leakage (vehicle complexity, BOM, sequence position, line state, temporal patterns)
2. **LightGBM + isotonic calibration** — calibrated probabilities for risk ranking
3. **Operational focus** — designed as a prioritization system, not a binary oracle

## Results

- **AUC 0.89** (cross-validation: 0.877 +/- 0.005)
- Alerting the **top 30% risk vehicles** captures **~85% of severe stoppages**
- 3x efficiency improvement vs. uniform resource distribution

## Key Insights

- The 8 lines have identical overall stoppage rates (40-42%), but 3 lines concentrate 72% of severe downtime
- Night shift doesn't generate more stoppages, but each one lasts 4x longer (fewer staff = longer resolution)
- Tool failures are consequences, not causes (81% occur after the stoppage starts)
- The plant is optimized for a specific vehicle profile; atypical vehicles reach 48% stoppage rate vs 33% for standard

## Tech Stack

Python, LightGBM, pandas, scikit-learn, matplotlib, seaborn

## Repository Structure

```
├── src/                 # Main prediction pipeline
├── entregables/         # Final notebook, documentation, presentation
├── enunciado/           # Challenge description
└── README.md
```

## Team

Equipo 17 - Ford Hackathon Valencia 2026
