# Stakeholder Summary

## Recommendation

Test the 29 SEK increase before a broad rollout. The model says the price increase is likely to make money, but it also increases churn. Because the data is historical and observational, leadership should validate the decision with a randomized experiment before exposing the full Standard customer base.

## Monday-Morning Decision

- Do not broad-roll out in Q2.
- Approve a randomized pricing test with about 9.0k eligible Standard customers per arm, larger if segment-level readouts are required.
- Exclude legally or contractually restricted customers and active complaint, hardship, retention, or unresolved billing cases.
- Start with stable and core Standard segments; hold out or separately test new/monthly-contract and low-usage customers.
- Make the rollout decision after the full 90-day churn window. Roll out only if the test shows positive net revenue and no unacceptable customer damage in important groups.

## Expected Impact

- If we raise the Standard 20GB price by 29 SEK, the model estimates that 90-day churn rises from 6.9% to 8.2%.
- Modeled churn uplift: 1.35 percentage points.
- Scaled incremental churn over the 90-day window: about 24,300 customers.
- The extra revenue from customers who stay is larger than the modeled revenue lost from extra churn.
- Modeled 90-day net revenue impact at 1.8M subscribers: 141.1M SEK.
- Annualized net revenue planning scenario: 517.9M SEK. This uses the same 90-day churn model for a 12-month planning view; it is not a measured annual result.
- Average annualized revenue lift per Standard customer: 288 SEK.

## Business Sensitivity Range

| case                      |   churn_uplift_multiplier |   horizon_months |   extra_cost_per_customer_sek |   eligible_or_realization_rate |   revenue_or_margin_multiplier |   churn_uplift_pp |   incremental_churn_scaled | net_revenue_scaled_sek   |   avg_revenue_lift_per_customer_sek |
|:--------------------------|--------------------------:|-----------------:|------------------------------:|-------------------------------:|-------------------------------:|------------------:|---------------------------:|:-------------------------|------------------------------------:|
| zero_price_effect         |                      0    |               12 |                             0 |                            1   |                            1   |              0    |                          0 | 588.7M                   |                                 327 |
| optimistic_0_75x          |                      0.75 |               12 |                             0 |                            1   |                            1   |              1.01 |                     18,225 | 535.6M                   |                                 298 |
| base_1x                   |                      1    |               12 |                             0 |                            1   |                            1   |              1.35 |                     24,300 | 517.9M                   |                                 288 |
| conservative_1_25x        |                      1.25 |               12 |                             0 |                            1   |                            1   |              1.69 |                     30,375 | 500.2M                   |                                 278 |
| downside_2x               |                      2    |               12 |                             0 |                            1   |                            1   |              2.7  |                     48,599 | 447.1M                   |                                 248 |
| severe_5x                 |                      5    |               12 |                             0 |                            1   |                            1   |              6.7  |                    120,564 | 237.7M                   |                                 132 |
| adverse_10x               |                     10    |               12 |                             0 |                            1   |                            1   |             12.79 |                    230,159 | -80.3M                   |                                 -45 |
| downgrade_credit_cost     |                      1    |               12 |                            50 |                            1   |                            1   |              1.35 |                     24,300 | 427.9M                   |                                 238 |
| retention_cost            |                      1    |               12 |                            75 |                            1   |                            1   |              1.35 |                     24,300 | 382.9M                   |                                 213 |
| eligible_80pct            |                      1    |               12 |                             0 |                            0.8 |                            1   |              1.35 |                     19,440 | 414.3M                   |                                 230 |
| contribution_margin_70pct |                      1    |               12 |                             0 |                            1   |                            0.7 |              1.35 |                     24,300 | 362.5M                   |                                 201 |
| short_horizon_90d         |                      1    |                3 |                             0 |                            1   |                            1   |              1.35 |                     24,300 | 141.1M                   |                                  78 |

The sensitivity table is the main uncertainty view for decision-making because it includes model-specification and execution scenarios. The bootstrap below is narrower because it only resamples customer mix with the fitted model fixed.

## Revenue Bridge

- Full-book list-price opportunity, before baseline churn adjustment: 626.4M SEK.
- Baseline-churn adjustment: -37.7M SEK.
- Annualized gross price uplift: 588.7M SEK.
- Annualized incremental churn loss: -70.8M SEK.
- Annualized net impact: 517.9M SEK.
- Break-even churn uplift: 11.79 percentage points versus modeled 1.35 percentage points. Treat break-even as a hard stop, not the normal rollout threshold.

Assumptions: revenue is shown before VAT and margin adjustments because those inputs are unavailable. The base case assumes eligible Standard customers receive the change, churn occurs halfway through the 90-day window, and no additional downgrade, credit, competitor-response, or care-capacity cost beyond sensitivity scenarios.

## Fixed-Model Customer-Mix Interval

- Churn uplift interval: 1.31 to 1.39 percentage points.
- Annualized net impact interval: 515.0M to 520.7M SEK.

This interval captures sample/customer-mix variation only. It does not capture causal uncertainty, omitted confounding, model-specification risk, competitor response, downgrade behavior, billing execution, or customer-care effects.

## Price Response In Business Terms

| segment           |   customers |   price_increase_sek | baseline_churn   | scenario_churn   |   churn_uplift_pp |   additional_churners_per_100k |
|:------------------|------------:|---------------------:|:-----------------|:-----------------|------------------:|-------------------------------:|
| all_standard      |        6270 |                   10 | 6.9%             | 7.3%             |              0.43 |                            434 |
| all_standard      |        6270 |                   29 | 6.9%             | 8.2%             |              1.35 |                          1,350 |
| monthly_contract  |         769 |                   10 | 17.6%            | 18.8%            |              1.25 |                          1,247 |
| monthly_contract  |         769 |                   29 | 17.6%            | 21.4%            |              3.8  |                          3,801 |
| 24mo_contract     |        2188 |                   10 | 1.7%             | 1.8%             |              0.11 |                            109 |
| 24mo_contract     |        2188 |                   29 | 1.7%             | 2.0%             |              0.35 |                            347 |
| non_autopay       |        3283 |                   10 | 9.1%             | 9.7%             |              0.54 |                            540 |
| non_autopay       |        3283 |                   29 | 9.1%             | 10.8%            |              1.67 |                          1,669 |
| low_usage_lt5gb   |         634 |                   10 | 17.6%            | 18.7%            |              1.1  |                          1,104 |
| low_usage_lt5gb   |         634 |                   29 | 17.6%            | 21.0%            |              3.35 |                          3,352 |
| high_usage_ge18gb |        1335 |                   10 | 2.2%             | 2.3%             |              0.02 |                             24 |
| high_usage_ge18gb |        1335 |                   29 | 2.2%             | 2.3%             |              0.08 |                             77 |

## Model Evidence

- Standard-only price-response validation ROC AUC: 0.753; average precision: 0.214; Brier score: 0.059.
- Broader churn-risk logistic validation ROC AUC: 0.766; average precision: 0.233; Brier score: 0.066.
- LightGBM validation ROC AUC: 0.765; average precision: 0.227; Brier score: 0.067.
- Scikit-learn histogram gradient boosting validation ROC AUC: 0.760; average precision: 0.225; Brier score: 0.067.
- LightGBM is included as a stronger modern tabular benchmark for nonlinear churn risk. It is not used as the price-decision model unless it clearly improves validation and remains explainable. The Standard-only logistic model is still used for the price scenario because it has one centered price term and pre-specified interactions, making the price response easier to explain and audit.

## Main Caveat

Customers were not randomly assigned prices. Customers already paying different prices may differ in tenure, contract type, promo status, usage, autopay, and other traits. Even after controlling for these things, the model does not prove that price caused the churn difference. 1.6% of Standard customers would have a scenario price above the highest observed Standard price in the snapshot, so part of the simulation is extrapolative.

## Commercial Segment Actions

| commercial_segment      |   scaled_customers |   churn_uplift_pp |   incremental_churn_scaled | annual_revenue_lift_scaled_sek   | cost_of_excluding_scaled_sek   | recommended_action         |
|:------------------------|-------------------:|------------------:|---------------------------:|:---------------------------------|:-------------------------------|:---------------------------|
| non_autopay             |            559,522 |              1.81 |                     10,118 | 153.8M                           | 153.8M                         | include_with_mitigation    |
| promo_customer          |            359,713 |             -0.05 |                       -163 | 118.2M                           | 118.2M                         | include_with_monitoring    |
| core_standard           |            353,397 |              1.57 |                      5,535 | 101.1M                           | 101.1M                         | include_with_mitigation    |
| stable_24mo_tenured     |            294,545 |              0.23 |                        666 | 99.6M                            | 99.6M                          | include_in_test_first      |
| low_usage               |             90,144 |              1.25 |                      1,128 | 24.9M                            | 24.9M                          | include_with_mitigation    |
| new_or_monthly_contract |            142,679 |              4.92 |                      7,016 | 20.3M                            | 20.3M                          | exclude_or_test_separately |

Segment hierarchy note: customers can have multiple risk flags. The mutually exclusive segment table uses a first-match hierarchy for rollout planning: new/monthly contract under 12 months, then low usage, promo, non-autopay, stable 24-month tenured, then core Standard.

## Rollout Playbook

| commercial_segment      | recommended_action         | communication                                                    | mitigation_offer                                        | owner                              | primary_kpi                           | fallback_action                                                  |
|:------------------------|:---------------------------|:-----------------------------------------------------------------|:--------------------------------------------------------|:-----------------------------------|:--------------------------------------|:-----------------------------------------------------------------|
| non_autopay             | include_with_mitigation    | Standard notice plus payment convenience nudge                   | Autopay migration incentive instead of blanket discount | Billing + CRM                      | Payment failures and churn uplift     | Hold rollout if payment failures or contacts spike               |
| promo_customer          | include_with_monitoring    | Explain end of legacy discount or value change clearly           | Targeted save offer for high-risk responders            | Retention + Legal                  | Complaints, credits, and churn uplift | Separate test if complaint guardrail fails                       |
| core_standard           | include_with_mitigation    | Standard notice; emphasize continued 20GB value                  | Reactive retention save only                            | Pricing + Customer Base Management | Net revenue and churn uplift          | Roll out by risk tier if aggregate passes but churn concentrates |
| stable_24mo_tenured     | include_in_test_first      | Standard price-change notice with value reminder                 | No proactive discount; monitor complaints               | Pricing + CRM                      | Net revenue per assigned customer     | Pause if complaints exceed guardrail                             |
| low_usage               | include_with_mitigation    | Offer plan-fit messaging and downgrade path                      | Downgrade option or targeted retention credit           | CRM + Product                      | Downgrades, churn, and net revenue    | Exclude from broad rollout if downgrades offset uplift           |
| new_or_monthly_contract | exclude_or_test_separately | If tested, use stronger value and contract-flexibility messaging | Retention treatment or delayed increase                 | Customer Base Management           | Segment churn uplift and complaints   | Exclude or delay if segment churn exceeds guardrail              |

## Validation Experiment

Run a customer-level randomized test among eligible Standard 20GB customers. Assign some eligible Standard customers to the 29 SEK increase and keep a control group at the current price. Use about 9.0k customers per arm to detect a move from 7.0% to 8.1% churn with about 80% power, and increase the sample if segment-level readouts are required. Stratify by predicted churn risk, tenure, contract type, current price band, promo status, and region. Observe at least one full 90-day churn window, with early monitoring for complaints, support contacts, downgrades, payment failures, and customer satisfaction if available.

Roll out only if net revenue per assigned customer is positive with a lower confidence bound above zero, aggregate churn uplift stays below the agreed threshold, no major segment has unacceptable churn, and complaints, support contacts, downgrades, and payment failures stay within agreed limits. If the average result is positive but specific groups react badly, stop, adjust, or roll out by segment rather than broadly.
