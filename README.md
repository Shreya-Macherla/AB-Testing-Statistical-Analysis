# A/B Testing & Statistical Experiment Analysis
[![Python](https://img.shields.io/badge/Python-3.8+-green)](https://python.org)
[![SciPy](https://img.shields.io/badge/Stats-SciPy-blue)](https://scipy.org)
[![Bayesian](https://img.shields.io/badge/Analysis-Frequentist%20%2B%20Bayesian-purple)](https://github.com/Shreya-Macherla/AB-Testing-Statistical-Analysis)

## Business Problem

Companies like Booking.com, Adyen, and Coolblue run hundreds of A/B tests per week. Every experiment needs rigorous statistical analysis to answer: *did the change actually work, and how confident are we?* This project implements the full experiment analysis workflow — from pre-test power analysis to stakeholder-ready results.

## What This Project Covers

| Stage | Method | Why It Matters |
|-------|--------|---------------|
| Experiment design | Power analysis — minimum sample size | Prevents underpowered tests |
| Descriptive stats | Conversion rates by group + lift calculation | First check before any tests |
| Frequentist testing | Two-proportion z-test | Industry standard — gives p-value + CI |
| Bayesian analysis | Beta-Binomial conjugate model | Gives P(treatment > control) — more intuitive for stakeholders |
| Visualisation | 5-panel dashboard (rates, lift CI, posteriors) | Communicates results clearly |
| Stakeholder output | Structured text summary + recommendation | SHIP IT / DO NOT SHIP verdict |

## Dataset

| Source | Details |
|--------|---------|
| Synthetic generator (default) | Realistic 10K-user experiment, control ~12%, treatment ~12.7% |
| [Kaggle A/B Testing dataset](https://www.kaggle.com/datasets/zhangluyuan/ab-testing) | 294K rows, real e-commerce experiment |

No API key or Kaggle login required to run — the synthetic generator activates automatically.

## Key Results (synthetic data)

| Metric | Value |
|--------|-------|
| Control conversion rate | 11.54% |
| Treatment conversion rate | 12.50% |
| Relative lift | +8.32% |
| p-value | 0.140 |
| Statistically significant? | No (p > 0.05) — underpowered test |
| P(Treatment > Control) Bayesian | 92.9% |
| Recommendation | **DO NOT SHIP** (insufficient sample size) |

> The experiment demonstrates that an 8.3% lift is directionally positive but the test is underpowered (required: 47,036 per group). This is intentional — the pipeline correctly identifies when to stop and re-run with more data.

## Results Dashboard

![A/B Test Results](outputs/ab_test_results.png)

## Quickstart

```bash
git clone https://github.com/Shreya-Macherla/AB-Testing-Statistical-Analysis
cd AB-Testing-Statistical-Analysis
pip install -r requirements.txt
python ab_test_analysis.py
```

Output saved to `outputs/ab_test_results.png`.

## Repository Structure

```
AB-Testing-Statistical-Analysis/
├── ab_test_analysis.py     # Full pipeline: power analysis → Bayesian → viz
├── requirements.txt
├── outputs/
│   └── ab_test_results.png # 5-panel results dashboard
└── README.md
```

## Tools

`Python 3.8` `SciPy` `NumPy` `Pandas` `Matplotlib`
