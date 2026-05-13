# Causal ML Policy Simulator

Estimate treatment effects and simulate policy decisions using causal inference instead of correlation-only machine learning.

## Why This Project Exists

Prediction answers "what is likely to happen?" Causal inference asks "what would change if we intervene?" This project uses the Lalonde job-training dataset to compare naive differences with covariate-adjusted treatment effects.

## Demo

- Static report: `docs/index.html`
- Metrics artifact: `artifacts/report_metrics.json`
- Next app target: Streamlit decision simulator for policy thresholds

## Dataset

The baseline uses the public Lalonde dataset, a classic observational/semi-experimental dataset for evaluating job-training programs. The outcome is 1978 earnings, and the treatment is program participation.

## Method

The report compares:

1. Naive treated-minus-control mean difference.
2. Covariate-adjusted OLS treatment effect.
3. Covariate balance diagnostics using standardized mean differences.

## Architecture

```text
raw Lalonde data -> balance audit -> naive ATE -> adjusted OLS effect -> policy report
```

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/build_report.py
pytest
```

## Limitations

The adjusted estimate depends on observed covariates and linear-model assumptions. It should be read as a causal workflow demonstration, not a definitive policy recommendation.

