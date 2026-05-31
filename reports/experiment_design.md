# Experiment Design

## Decision

Test the 29 SEK Standard 20GB price increase before broad rollout. The historical model says the idea looks financially attractive, but it also increases churn. A randomized test is needed before leadership treats the uplift as causal.

## Population

- Include eligible Standard 20GB postpaid customers.
- Exclude customers where a price change is legally or contractually restricted.
- Exclude active complaint, hardship, retention, or unresolved billing cases if those flags are available.
- Run billing-cycle timing consistently so treatment and control have comparable exposure windows.

## Design

- Unit: customer.
- Allocation: 50/50 treatment versus control.
- Treatment: 29 SEK monthly price increase with the intended production communication.
- Control: current pricing and normal communication.
- Stratification: churn-risk band, tenure band, contract type, current price band, promo status, and region.
- Analysis: intent-to-treat on all assigned eligible customers.

## Sample Size

Using a two-sided 5% significance test and 80% power, detecting a churn move from 7.0% to 8.1% requires about 9,044 customers per arm. Use a larger test if leadership wants reliable segment-level readouts or complaint guardrails.

## Duration

Observe at least one full 90-day churn window after price communication. Monitor guardrails weekly during the first billing cycle.

## Primary Metrics

- 90-day churn.
- Net revenue per assigned customer.

## Guardrails

- Complaint rate.
- Support contacts.
- Downgrades or plan migrations.
- Payment failures.
- Retention credits.
- Customer satisfaction if available.

## Go/No-Go Gates

- Roll out: net revenue per assigned customer is positive and its lower confidence bound is above zero; aggregate churn uplift is no more than 2.0 percentage points; no priority segment exceeds 3.0 percentage points uplift; complaint and support-contact rates are each no more than 25% above control; downgrade or migration rate is no more than 2.0 percentage points above control; payment failures are no more than 1.0 percentage point above control.
- Segment rollout: the average economics pass, but one or more segments breach segment churn, downgrade, complaint, or support limits.
- Redesign: net revenue is positive, but communication creates confusion, care contacts spike, credits/downgrades offset material upside, or high-risk groups respond worse than expected.
- Stop: net revenue lower confidence bound is at or below zero, aggregate churn uplift exceeds 2.0 percentage points, any priority segment exceeds 3.0 percentage points, or churn reaches the hard break-even stop of 11.79 percentage points.

Break-even is a hard stop, not the normal rollout threshold. The commercial rollout threshold is deliberately tighter to protect customer experience and brand risk.

## Commercial Follow-Up

If the test passes, roll out first to segments with stable contracts and lower modeled churn response. Keep high-risk or low-usage customers in a separate test or mitigation path.
