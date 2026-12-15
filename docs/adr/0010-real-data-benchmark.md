# 0010. Benchmark the training recipe on real card transactions

**Status:** Accepted

## Context
The scoring model trains on the producer's own synthetic transactions (ADR 0001). Its test
PR-AUC of 0.99 and 100% recall on card testing measure how well it finds patterns the generator
put there, not how it would do on real fraud. A reader cannot tell from those numbers whether
the recipe (time split, class weights, threshold set on validation) works on real data.

## Decision
`training/real_benchmark.py` applies the same recipe to the real ULB credit-card set (284,807
transactions over two days of September 2013, 492 frauds; OpenML 1597, checksum-pinned):
chronological 60/20/20 split, the same XGBoost parameters with `scale_pos_weight`, threshold on
validation, metrics on the test period, a logistic regression as the baseline, and a bootstrap
interval for PR-AUC. The threshold policy is the highest recall at 80% precision on validation,
fixed before the test period was scored. The `real-data-check` workflow reruns it every Monday
and fails if a committed number moves.

## Alternatives considered
- **Train the scoring model on the real set.** Its features are PCA components the stream does
  not produce and it has no card identifier, so the model could not score the stream and the
  per-card state (ADR 0008) would have nothing to work on.
- **Other public sets with card identifiers (PaySim, Sparkov).** Also simulated; they would
  replace one generator with another.
- **Keep the 95% precision floor of ADR 0004.** On validation the threshold that reaches it is
  so high (0.99) that it trades recall for a precision the test period does not keep: there it
  catches 65% of fraud at 89% precision, against 76% at the same 89% with the 80% floor. Four
  genuine alerts in five is a common working level for a fraud review queue. (This comparison
  was run after the policy was fixed, as a check of the choice, not to make it.)

## Consequences
- The README reports both: synthetic numbers for the streaming system, real numbers for the
  recipe (PR-AUC 0.78, 76% of fraud caught at 89% precision on the test period).
- The test period has 75 frauds, so intervals are wide: XGBoost's PR-AUC interval
  (0.69 to 0.86) overlaps the baseline's (0.63 to 0.86). The data does not show that XGBoost
  beats a linear model here.
- The per-card velocity and travel features are tested only on synthetic data.
