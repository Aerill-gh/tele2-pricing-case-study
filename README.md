# Senior Data Scientist — Take-Home Case Study

You'll work with a synthetic mobile-subscription dataset and produce a recommendation for a price change.

**Time expected:** 4–6 hours.
**Deliverable:** Treat the repo as something you'd hand to a teammate — we'll read it as if it were going into our codebase, and prepare a short deck (or equivalent) you'd be comfortable putting in front of our Director of Commercial. Format details are up to you.

Keep it compact. We have a one-hour session to walk through it together, so trim anything that doesn't earn its place.

> **On AI tools:** Feel free to use coding agents or any other AI tooling. We don't think it makes sense to ask you to work with one hand tied behind your back. That said, in the defense we'll go through your notebook in detail, and you should be ready to explain and defend every choice in it, no matter how it got there.

---

## Context

You've just joined the Pricing Analytics team at a Swedish mobile operator. Product leadership is considering a **29 SEK/month price increase on the "Standard 20GB" postpaid plan** (today 249 SEK, ~1.8M subscribers). The stakeholder's question to you:

> *"What happens to churn and revenue if we raise the price by 29 SEK? Who's most at risk? Should we do it?"*

You have `data/telecom_pricing.csv`: a snapshot of 20,000 customers with their plan, price, usage, tenure, contract, and whether they churned in the 90 days after the snapshot date.

The snapshot was taken at the end of December 2024; the 90-day churn window covers Jan–Mar 2025. You're advising the Director of Commercial in Q2 2025.

## Data

One row per customer.

| Column | Description |
|---|---|
| `customer_id` | Unique ID |
| `age`, `region` | Demographics |
| `tenure_months` | Months as a customer at snapshot date |
| `plan_type` | `Basic` (10GB), `Standard` (20GB), `Premium` (unlimited) |
| `monthly_price_sek` | Actual monthly price paid in SEK. Varies within plan due to legacy pricing and past promos. |
| `avg_monthly_gb` | Average data usage in the 3 months before snapshot |
| `contract_type` | `monthly`, `12mo`, `24mo` |
| `autopay` | 1 if on direct debit |
| `got_promo_2024` | 1 if the customer received a retention discount in 2024 |
| `churned_90d` | **Target.** 1 if the customer churned within 90 days after the snapshot |

## What we want from you

Three things, organized however you prefer:

1. **How does churn respond to price?** Build a model (or models) to quantify it. Pick the techniques you think fit. We care about your reasoning, not a leaderboard score.
2. **What would you tell the stakeholder?** Turn the analysis into a recommendation. Should we raise the price? For whom? What's the expected revenue impact, and how uncertain are you about it? The stakeholder is numerate, but not a statistician.
3. **How would you validate it?** Leadership isn't going to act on historical data alone. Sketch an experiment: what you'd test, on whom, for how long, and how you'd decide whether it worked.

## Logistics

- Python. Any libraries you like.
- Fork this repository, commit your work there, and send us the link to your fork.

Good luck.
