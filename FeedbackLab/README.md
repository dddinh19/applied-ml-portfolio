# FeedbackLab — off-policy evaluation and experiment design

A reproducible finite-context bandit simulation with known target-policy value, IPS/SNIPS/DM/DR estimators, two-fold cross-fitted reward predictions, overlap checks, repeated experiments, and an A/B proposal.

## Run

```sh
./run.sh feedback demo --n 5000 --repeats 50 --seed 42
./run.sh feedback power --baseline 0.10 --mde 0.01
./run.sh feedback estimate \
  --logs FeedbackLab/outputs/demo/example_logs.csv \
  --environment FeedbackLab/outputs/demo/environment.json \
  --output FeedbackLab/outputs/recomputed_estimates.json
```

Commands run from the workspace root. The power command returns an approximate required user count per arm, not a guarantee of experiment duration.

## Experiment

The context distribution and context/action expected rewards are fixed by a seed. A fixed target policy favors high-reward actions; the logging policy over-exposes one historically popular action. Exploration rates 0.5, 0.1, and 0.02 are compared using independent repeated logs.

The target value is computed exactly from the known context distribution and complete reward matrix. The estimators see only logged feedback; this known value is used solely for evaluating estimator error.

For each run, the implementation compares naive reward, direct modeling, IPS, SNIPS, DR, misspecified DM/DR, and clipped IPS/DR. It reports bias, RMSE, 95% interval coverage, ESS, maximum/99th-percentile weights, and minimum logged propensity.

A zero-exploration target-support violation is explicitly rejected. Weight clipping is separately labeled as biased; it does not recover unsupported outcomes.

## Log contract

CSV columns: `round_id,context_id,action,reward,propensity`.

Context and action IDs are zero-based indices into the supplied matrices. The JSON environment must include `target_policy` and `behavior_policy`, each shaped contexts × actions with nonnegative rows summing to one. Logged propensities must match the supplied behavior probability for each logged action.

The estimator CLI assumes IID rows and stationary policies represented by those matrices. It is not a universal adapter for arbitrary continuous contexts, adaptive logging, slates, or repeated-user observational data.

The [Open Bandit Dataset](https://github.com/st-tech/zr-obp) is supported by the separate fixed-position benchmark described below. The core simulation and estimators do not depend on it.

## Uncertainty and DR

The reward model estimates smoothed context/action means on one fold and predicts the other, then swaps folds. An intentionally misspecified alternative ignores context.

IPS and DR intervals use normal pseudo-outcome/influence approximations. SNIPS uses its ratio influence function. Repeated simulations measure actual coverage. DM intervals omit reward-model fitting uncertainty and are diagnostic only. Small exploration may make asymptotic intervals unreliable.

## Outputs

- [Experiment report](outputs/demo/REPORT.md)
- [A/B proposal](outputs/demo/AB_PROPOSAL.md)
- `metrics.json`: aggregates, exact value, and reliability summaries.
- `repeated_runs.csv`: every run/estimator/error/interval.
- `weight_diagnostics.csv`: overlap diagnostics.
- `environment.json`, `example_logs.csv`: reproducible policies and feedback.
- `manifest.json`: configuration, source hashes, and environment versions.

No real online A/B test or business lift has been measured.


## Real-data benchmark (recommended)

[REAL_OBD.md](REAL_OBD.md) documents the full men's campaign from the Open Bandit Dataset. The real-data entry point is:

```sh
.venv-esci/bin/python -m FeedbackLab.obd_benchmark
```

It compares IPS, SNIPS, DM, DR and clipped DR on real randomized and Thompson-sampling feedback, with chronological training/validation/test and a decision gate for a learned challenger. See the report for data download and limitations. This is a fixed-slot CTR evaluation, not a full-slate experiment.
