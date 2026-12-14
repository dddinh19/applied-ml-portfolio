# FeedbackLab: real logged-feedback policy evaluation

## Problem and data

Given a historical policy's logged actions, click outcomes and action propensities, estimate whether an alternative recommendation policy is worth a controlled online test. This is not another relevance-ranking model; it addresses the decision after a recommender has been built.

Source: [ZOZO Open Bandit Dataset](https://huggingface.co/datasets/zozonext/open-bandit), [Saito et al., NeurIPS 2021](https://arxiv.org/abs/2008.07146). The dataset is CC BY 4.0. The full men's campaign contains uniform-random and Bernoulli Thompson-sampling (BTS) traffic. Use only position 1 (left slot), 34 possible items, anonymous categorical context and binary click. Propensity is the logged probability of recommending the item in that position. No slate-level or user-level treatment effect is claimed.

## Protocol

- Train a regularized logistic reward model on the random arm, Nov 24–26, 2019 (64,670 impressions, 371 clicks). Features: item ID, four user categories and item-by-category interactions. Predict each candidate's click probability independently.
- Define a fixed candidate policy: with probability m choose the model's highest-scoring item; with probability 1-m choose uniformly across 34 items. Compare m=0, .25, .5, .75, 1 using only Nov 27–28 random logs (44,730 impressions, 217 clicks).
- Validation decision: require the lower endpoint of both paired DR and IPS approximate 95% hour-block bootstrap intervals to exceed zero relative to uniform; among eligible policies maximize DR. No candidate passed. Keep uniform, not because it is provably optimal, but because the available evidence does not justify switching to the learned policy. Preserve the largest-validation-DR challenger (m=1) for diagnostic reporting.
- Freeze the model and decision; test Nov 29–30 independently in both arms. 41,536 random impressions (224 clicks) and 371,500 BTS impressions (2,659 clicks). No test data used to select m.
- Benchmark estimation of the known uniform policy using BTS logs against its independently observed random-arm CTR. The latter is a noisy experimental reference, not exact ground truth.

## Held-out results

Rates below are percentages of impressions, not relative percentage lift.

| Estimator for uniform policy | Random logs | BTS logs |
|---|---:|---:|
| Observed click rate of logging policy | 0.5393% | 0.7157% |
| Direct method | 0.5811% | 0.6027% |
| IPS | 0.5393% | 0.5628% |
| SNIPS | 0.5393% | 0.5208% |
| DR | 0.5361% | 0.5438% |
| Clipped DR (cap 10) | 0.5361% | 0.6175% |

Uniform policy from BTS logs: DR closest to independently observed 0.5393% in this run. Approximate 95% hour-block bootstrap DR interval 0.4157–0.6587%. IPS, SNIPS and DR all have intervals covering the observed random-arm CTR; do not conclude DR is universally best. The direct model's greedy-policy predicted CTR was much larger than its held-out IPS/DR estimates, demonstrating the risk of using model predictions alone for choosing a new policy.

| Held-out policy | Logging arm | IPS CTR | DR CTR | Paired DR change vs uniform (percentage points) |
|---|---|---:|---:|---:|
| Uniform | Random | 0.5393% | 0.5361% | 0 |
| Greedy | Random | 0.5730% | 0.5967% | +0.0606 [−0.4066, +0.6119] |
| Uniform | BTS | 0.5628% | 0.5438% | 0 |
| Greedy | BTS | 0.8985% | 0.8798% | +0.3360 [−0.0368, +0.7857] |

Both intervals include zero. Do not promote the challenger or claim online lift. The historical BTS arm's observed CTR is higher than the random arm, but the new greedy policy has not been run online.

## Reliability

The importance weight is target_probability / logged_propensity. Uniform-target BTS effective sample size is only 646 of 371,500 impressions; largest weight 5,882, despite positive observed propensities. This is weak overlap. Greedy-target BTS ESS is 3,430. Clipping can bias an estimate of the original target-policy value and is shown only as sensitivity. Observed positive probabilities and catalog coverage are necessary checks, not proof of support for every context-action pair. BTS probabilities may vary over time; the supplied probabilities must be accurate.

DR reward predictions are from earlier random traffic, independent of holdout outcomes; DM can be biased if the model is wrong. In the controlled simulation, ground truth is exact and low-overlap/zero-support behavior can be studied directly. In the real dataset, hour-block bootstrap groups temporal shocks but cannot account for repeated users across hours (no user identity in selected columns); the intervals are diagnostic, not guaranteed coverage, especially with very extreme weights. Slot-level evaluation assumes the outcome can be interpreted conditional on this action in its original display setting; it does not prove what happens if all three positions are changed. Clicks do not establish purchases, engagement, or profit.

## Reproduce

From portfolio root, use an environment with numpy, pandas and scikit-learn (the existing .venv-esci works).

```sh
mkdir -p FeedbackLab/data/raw/obd
for policy in random bts; do
  curl -fL "https://huggingface.co/datasets/zozonext/open-bandit/resolve/main/$policy/men/men.csv?download=true" \
    -o "FeedbackLab/data/raw/obd/${policy}_men_full.csv"
done
.venv-esci/bin/python -m FeedbackLab.obd_benchmark
```

The smaller official GitHub sample also runs with `--sample`; it is a smoke test, not strong evidence. Full benchmark results: `outputs/obd_full_men/metrics.json` includes file hashes, counts, chronological split, validation decisions, estimator values, intervals and weight diagnostics. Synthetic experiment remains in `outputs/demo`. Public data is not committed to source control.

## Recommended next action

Keep the uniform reference in this experiment; there is insufficient evidence to promote the learned challenger. This is not a recommendation to replace the production BTS policy with uniform. If we obtain a new encouraging candidate from independent data, design a user-randomized controlled A/B test with engagement primary metric, preplanned sample size and guardrails; do not claim causality or business impact from this offline study. The existing A/B proposal and power calculator provide the design framework.
