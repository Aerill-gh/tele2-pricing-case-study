# Pricing Case Study

This repository contains a pricing analytics case study for a Swedish mobile operator. Product leadership is considering a 29 SEK/month increase on the Standard 20GB postpaid plan, currently priced at 249 SEK, with about 1.8M subscribers.

## Recommendation

Do not broad-roll out the price increase in Q2. Run a controlled pricing test first.

The historical model suggests the increase is revenue-positive, but the price-response estimate is based on observational price variation, not randomized evidence. The model should be treated as decision support for a test, not as causal proof.

Headline modeled results:

- Standard 90-day churn: about `6.9%` to `8.2%`.
- Churn uplift: about `+1.35 percentage points`.
- Incremental churn at 1.8M subscribers: about `24k` customers over the 90-day window.
- Primary modeled 90-day net revenue impact: about `141M SEK`.
- Annualized planning scenario: about `518M SEK`, explicitly extrapolated from a 90-day churn model.

## How To Reproduce

```bash
uv sync
.venv/bin/python -m src.run_analysis
.venv/bin/python -m src.create_notebook
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_pricing_case_study.ipynb
```

The notebook execution requires a local Jupyter kernel.

## Main Artifacts

- `notebooks/01_pricing_case_study.ipynb`: primary review artifact. It visibly loads the data, performs basic inspection and EDA, defines features, fits models, evaluates them, simulates the price increase, and states the recommendation.
- `reports/stakeholder_summary.md`: concise commercial recommendation.
- `reports/experiment_design.md`: randomized validation plan.
- `outputs/tables/`: validation, EDA, model, simulation, segment, and experiment-support tables.
- `outputs/figures/`: exported decision-supporting visuals.
- `src/run_analysis.py`: reproducible output-generation pipeline supporting the report artifacts.
- `src/create_notebook.py`: notebook generator. The generated notebook should not hide the case-study workflow behind a single analysis runner.
- `ai_tasks/`: planning, critique, and review artifacts.

## Model Hierarchy

The analysis uses several models for different purposes:

- **Standard-only price-response logistic regression**: main decision model for the `+29 SEK` scenario. It uses one centered Standard price term in 10 SEK units and pre-specified interactions with contract, promo, new-customer, low-usage, and high-usage indicators.
- **Broad regularized logistic regression**: churn-risk benchmark across all plans.
- **LightGBM**: modern nonlinear tabular benchmark for predictive churn risk. It is not used as the causal or price-decision model.
- **Scikit-learn histogram gradient boosting**: additional flexible benchmark.
- **Base-rate model**: simple baseline.

The Standard-only logistic model remains the price-decision model because the business question requires an auditable marginal price response, not just the strongest classifier.

## Data

Input data:

- `data/telecom_pricing.csv`

One row per customer. The target is `churned_90d`, indicating churn in the 90 days after the December 2024 snapshot.

Columns:

- `customer_id`
- `age`
- `tenure_months`
- `region`
- `plan_type`
- `monthly_price_sek`
- `avg_monthly_gb`
- `contract_type`
- `autopay`
- `got_promo_2024`
- `churned_90d`

## Key Assumptions

- The data is observational. The model estimates adjusted associations, not causal elasticity.
- The primary modeled business result is the 90-day net revenue impact.
- Annualized impact is scenario planning, not a measured annual result.
- Revenue is shown before VAT, gross margin, competitor response, customer-care capacity limits, and any unavailable legal or contract constraints.
- Customers who churn within the 90-day window are assumed to churn halfway through that window for revenue timing.
- Bootstrap intervals are fixed-model customer-mix intervals, not full uncertainty intervals.

## Validation Proposal

Run a randomized customer-level test among eligible Standard 20GB customers:

- 50/50 treatment/control.
- About 9.0k customers per arm to detect a move from 7.0% to 8.1% churn with about 80% power.
- Stratify by churn-risk band, tenure, contract type, current price band, promo status, and region.
- Observe at least one full 90-day churn window.
- Use intent-to-treat analysis.

Decision gates are defined in `reports/experiment_design.md`.

## Original Case Questions

The submission addresses:

1. How does churn respond to price?
2. What should we tell the stakeholder, including whether to raise price, for whom, expected revenue impact, and uncertainty?
3. How should leadership validate the decision before acting?
