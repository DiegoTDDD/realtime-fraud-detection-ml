# Spec 005: the training recipe on real card transactions

## Problem
Every reported metric came from transactions the project generates itself, with simple fixed
fraud patterns (PR-AUC 0.99, card-testing recall 100%). Those numbers show the model finds the
generator's patterns; they say nothing about real fraud, and a reviewer reads them that way.

## Requirement
- `training/real_benchmark.py` downloads the ULB credit-card set (OpenML 1597, sha256-pinned),
  applies the scoring model's recipe (time split 60/20/20, same XGBoost parameters, class
  weights, threshold on validation at 80% precision) and a logistic-regression baseline, and
  writes `training/real_benchmark.json` (PR-AUC with a bootstrap interval, ROC-AUC, alerts,
  frauds caught, false alarms, share of fraud amount caught) and `docs/screenshots/real_pr_curve.png`.
- The run is deterministic; `real-data-check.yml` reruns it on changes and every Monday and fails
  if the committed JSON changes.
- README and model card report the real numbers first and state what they do not test (the
  per-card features); ADR 0010 records the decision and the policy check.
- Unit tests cover the features, the threshold rule, the bootstrap, the checksum and `run()`.

## Tasks
- [x] T1 Benchmark script, results and curve
- [x] T2 Unit tests; coverage floor kept
- [x] T3 Real-data CI job
- [x] T4 README, model card, ADR 0010
- [x] T5 Carry the result to the streaming and agents projects and the site
