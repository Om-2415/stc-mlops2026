# Rollout plan: ai4i-clf challenger (max_depth 12) replacing the champion (max_depth 7)

**Change.** Same features, threshold (0.6044) and training data; deeper trees. Offline on the held-out
test set the challenger keeps recall at 0.897 and raises precision from 0.521 to 0.629, so it should
raise fewer false alarms for the same failures caught.

**Gate before any live traffic.** CI green (lint, 22 tests including the API contract tests), the
promotion gate (recall >= 0.80, precision >= 0.50), image `ai4i-api` built and its `/health` reporting the
expected version, and a 2-minute load test at 50 users with p95 no worse than the champion's by more than 20%.

| Stage | Traffic to challenger | Minimum duration | Move on when |
|---|---|---|---|
| 0. Shadow (optional) | 0% (mirrored, answers discarded) | 1 shift | predictions agree with the champion on >= 97% of readings |
| 1. Canary | 10% | 24 h and >= 5,000 requests | every metric below is inside its threshold |
| 2. Half | 50% | 48 h | same, plus at least one confirmed failure seen by each model |
| 3. Full | 100% | — | challenger becomes `@champion`; old version kept as `@previous` for 7 days |

**Metrics watched at every stage (per model version, from the request log and Prometheus).**

| Metric | Rollback threshold (challenger vs champion, same window) |
|---|---|
| HTTP 5xx error rate | > 0.5%, or > 2x the champion's |
| p95 latency | > 300 ms, or > 1.5x the champion's for 10 minutes |
| Alarm rate (share of label 1) | outside 0.5x to 2x the champion's (expected about 4 to 6%) |
| Mean failure probability / input drift (PSI on torque, tool wear, temperatures) | PSI > 0.2 on any input or mean probability shift > 0.05 |
| Recall on confirmed failures (from maintenance tickets, lagged) | any confirmed failure missed by the challenger that the champion would have caught |
| Validation (422) rate | > 2x the champion's (sign of a client or sensor problem, not the model) |

**Rollback.** Automatic for error rate and latency: set the router weight back to `champion 10 / challenger 0`
(one-line Nginx change, or move the `@challenger` alias) and page the on-call ML engineer. Model-quality
signals (alarm rate, drift, missed failure) trigger a manual rollback decision within one hour.

**Who decides.** The ML engineer on call runs the rollout and may roll back at any time without approval.
Moving from 10% to 50% and from 50% to 100% needs sign-off from the ML lead and the maintenance
(reliability) engineer who owns the machine line; the plant operations manager is informed.

**If the machine is safety-critical.** No live canary on decisions that can cause harm: run the challenger
in shadow mode only, with the champion's decision always in force, until it has seen enough confirmed
failures to show non-inferior recall with a confidence interval, not a point estimate. Rollback thresholds
become stricter (any missed failure is an automatic rollback), a human reviews every alarm the two models
disagree on, each stage needs a documented change request, validation report and sign-off by the safety
officer (traceable to the model version, data version and commit hash), and the rollout follows the
plant's management-of-change process and the applicable standard (for example IEC 61508 / ISO 13849
for functional safety, and the EU AI Act's requirements for high-risk systems).
