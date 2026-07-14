# Problem Brief

## The decision, not the prediction

A retail company can send a marketing e-mail to any customer in its base. Sending costs money
(creative, ESP platform fees, and a real risk of unsubscribes/fatigue that erodes future response).
The question this project answers is **not** "will this customer convert" — it is:

> **Which customers should receive the e-mail to maximize incremental profit?**

Those are different questions. A customer who converts after receiving an e-mail did not
necessarily convert *because of* the e-mail. Four latent segments exist in any treated population:

| Segment | Would buy without email? | Would buy with email? | Effect of email |
|---|---|---|---|
| Persuadables | No | Yes | **Positive — the only group worth targeting** |
| Sure things | Yes | Yes | Zero (wasted send cost) |
| Lost causes | No | No | Zero (wasted send cost) |
| Sleeping dogs / do-not-disturb | Yes | No | **Negative — actively harmful to send** |

A standard "predict conversion" classifier cannot distinguish these groups, because it only ever
observes the factual outcome for each customer (treated *or* control, never both) and it optimizes
for the wrong quantity: `P(convert | treated)` instead of `P(convert | treated) - P(convert | control)`,
i.e. the **individual treatment effect**. A conversion classifier's top decile will be dominated by
sure things (high baseline propensity to buy) — targeting them wastes send cost on customers who
were converting anyway. This project builds that baseline in Phase 3 specifically to demonstrate
the failure mode, then replaces it with uplift models that estimate the treatment effect directly.

## Success criterion

A targeting **policy** — send to the top-k% of customers ranked by predicted uplift — that produces
higher simulated incremental profit than:
1. send-to-everyone (blanket campaign), and
2. random targeting of the same size k, and
3. targeting by the baseline conversion model of the same size k.

Improvement is measured in dollars (Phase 7), not accuracy/AUC, because accuracy/AUC on the outcome
variable does not measure targeting quality — see `docs/` evaluation notes and Phase 5.

## Cost / margin assumptions (stated explicitly, used consistently across Phase 7)

These are placeholder assumptions, not observed real costs (Hillstrom's dataset has no cost data) —
documented here so the profit number in Phase 7 is auditable and defensible in an interview:

- **Cost per e-mail sent**: **$0.08** — mid-range ESP per-send cost (creative amortization + platform
  fee) for a mid-size retail sender. See `.env.example` / `src/config.py::EMAIL_SEND_COST`.
- **Margin per conversion**: **40% of observed spend** — the `spend` column in the dataset is
  customer revenue in the two weeks post-campaign, not profit. We apply a flat 40% gross-margin
  assumption typical of apparel/retail to convert revenue to profit. See
  `src/config.py::CONVERSION_MARGIN_RATE`.
- These numbers are intentionally simple (flat rates, not customer-specific) — the profit *curve
  shape* and the *relative* ranking of strategies is what the project demonstrates, and it is robust
  to reasonable changes in these constants. `src/evaluation/profit_curve.py` takes both as
  parameters so they can be re-run under different assumptions.

## What "done and good" looks like

See the checklist in the project spec (`Uplift_Engine_Data_Science_Project_Spec.pdf`, Section 9) —
reproduced and tracked against actual results in the top-level `README.md` once the project is
complete.
