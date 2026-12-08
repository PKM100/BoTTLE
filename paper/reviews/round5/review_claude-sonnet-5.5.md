# Round 5 review (claude-sonnet-5.5), BoTTLE, DMLR

## 1. SUMMARY
BoTTLE is a benchmark and predictor of VLA cost and latency across devices. It runs a closed-loop LIBERO simulation (E4), emulating inference latency as robot holds, to test whether latency changes success. It reports that a synchronous SmolVLA's success rate shows no detectable change from stalls at 182-1,500 ms. Deadline losses are then largely explained by a closed-form truncation rule. This revision reruns the 1,500 ms action-budget cell with the horizon lifted, and reframes the E4 claims as non-detections with explicit CI half-widths.

## 2. VERDICT
`VERDICT: Accept — 8/10`

## 3. STRENGTHS
- The rerun fixes the one confound I had flagged. With robosuite's 1,000-step horizon lifted, failures now run all 280 actions. The 1,500 ms cell reads 78% vs. 78% on the matched 50 stock episodes, with 4 flips each way. `sim_truncation.json` agrees: `sweep-1500ms-actbudget` has observed 0.78, stock 0.78 and 84% episode agreement.
- The design is clean. Action-budget and deadline estimands are separated, a same-machine stock reference is used, and seeds are shared. The 4% stock-vs-stock disagreement gives a noise floor for the 12-16% flip rates.
- Honest statistics: task-level bootstrap, exact sign-flip with its power limit stated, and Wilson CIs flagged as assuming independence.
- Claims are scoped. The text says "non-detection, not equivalence", states no equivalence margin, and gives explicit CI half-widths. It admits that losses up to 11 and 18 points are not excluded.
- Eq. trunc is now conditional and makes a falsifiable prediction. It predicts 79/79/68/0% against 77/76/67/0% observed, and the text correctly states that this is aggregate agreement and not episode-level agreement.
- The 630 ms decomposition (80 → 76 → 70 → 67) is labelled cross-machine, with the 89/100 agreement stated. The text also states that truncation is only the "largest identified component" and that the stall component's CI reaches 11 points.
- The paper volunteers the failure modes: the 2.6x action-ratio tail, the benign-case caveat (robot still, nothing moves on its own), and the withdrawal of the "robust winner" claim for E3.

## 4. WEAKNESSES / THREATS TO VALIDITY
- **E4 covers one policy, one suite, one chunk size.** It uses SmolVLA, LIBERO-Spatial and H=10 under synchronous execution. The 80% stock rate is below the published 90%, and task 5 almost always fails. The "Consequence for BoTTLE" paragraph generalizes to "E3's model". The wording is restricted to synchronous SmolVLA, which is adequate, but the evidence base for the cost model overall is narrow.
- **Resolution is weak where it matters most.** At 630 ms, Δ=-4 with CI [-11,+3]. At 1,500 ms, CI is ±18 on n=50. The abstract and Limitations state this honestly. Even so, the phrase "supports E3's model" up to 308 ms rests on ±6 points, and that is real power only for small losses.
- **The 630 ms decomposition mixes machines.** It combines M5 action counts with Colab deadline outcomes, and the M5-Colab stock agreement is 96/100. The 3-point residual (70% → 67%) is within noise, and the paper only partially acknowledges that "largest identified component" is not a statistically separated component.
- **Action counts in the 92-97% within-±10% statement.** `sim_truncation.json` gives 97% (308 ms) and 94% (1,500 ms) for the action-budget runs. The t4-measured entry (deadline run) is 89%. The 92% lower bound should be checked against the table's 182/630 ms cells, and the source (deadline or action-budget) of each figure should be labelled.
- **Task 5 swings both ways.** It goes from 0/5 to 3/5 at 1,500 ms, and task 9 from 5/5 to 2/5. Per-task swings of this size with n=5 are consistent with noise, but they also show that the "preserved success rate" can hide task-specific harm. The text notes this but does not test heterogeneity.
- **Benign setting.** Holds emulate stalls as zero-delta actions in a quasi-static scene. This is not a real asynchronous robot. E4 therefore validates the simulator's treatment of latency, not real-robot behaviour. The paper says so, but the abstract's framing is still stronger than that.
- **The E3 deadline correction is only illustrative.** The s0/s_l factors (1.01, 1.05, 1.48) are computed under E4's 14 s budget and not under E3's. They are not folded into the Monte Carlo, and the paper explicitly declines to claim that E3's rankings survive. This is honest, but it leaves E3's cost headline unsettled under a deadline.

## 5. ARE THE NEW-THIS-REVISION CHANGES ADEQUATELY APPLIED?
- **Uncapped 1,500 ms rerun: yes.** This resolves the horizon-censoring and wrong-baseline problems from round 4. The Setup describes the lifted horizon, the matched 50-episode baseline is used, and the Table caption matches. The numbers agree with `sim_truncation.json`.
- **Non-detection framing with CI half-widths: yes.** Abstract, E4, Consequence and Limitations are consistent (±5-6, -11..+3, ±18). No equivalence margin is claimed. The wording "success rate is preserved while individual outcomes are not" is acceptable, though "preserved" is a bit strong against a ±18 interval.
- **Quantified, cross-machine decomposition: yes.** The 80/76/70/67 chain is stated, with the cross-machine caveat and 89/100 agreement. The residual -3 is reported rather than hidden.
- **Conditional truncation rule: yes.** The "if a stalled episode keeps the outcome and action count" conditional is present, with an aggregate justification. Counts (79/79/68/0, one truncated at 182 and 308 ms, 78% on matched 50) match the JSON.
- **Narrowed wording, 2.6x tail, benign case, robot time per setting: yes.**
- **E3 robust-winner claim removed, 630/632 reconciled, Orin Nano "marginally" real-time: yes.** I found no remnants.

## 6. REQUIRED FIXES
No blocker remains. The residual issues are presentational.
1. **writing-only.** Replace "success rate is preserved" with "not detectably changed" wherever the interval exceeds about ±10 points (1,500 ms). Label the decomposition's 70% → 67% residual as within noise.
2. **writing-only.** Specify the source (deadline or action-budget run) for each "92-97% within ±10%" figure, and make it match the JSON.
3. **writing-only.** State in the abstract that E4 covers one policy, one suite and one chunk size.
4. **Optional NEW-EXPERIMENT, not required.** Repeat the action-budget test on a second policy (e.g. pi0.5, GR00T) or a second suite, or use more seeds at 630 and 1,500 ms to narrow the CIs.

## 7. QUESTIONS FOR THE AUTHORS
1. With the horizon lifted, does the 1,500 ms action-budget stock baseline (78%, 50 episodes) come from an M5 stock run with the same lift, or from the earlier stock run? Please confirm that the stock comparison is equally uncapped.
2. What equivalence margin would you consider decision-relevant for a deployment-cost model (e.g. 5 points)? How many episodes would be needed to establish it at 630 ms?
3. Task 5 goes from 0/5 to 3/5 at 1,500 ms. Is that explained by re-randomization of an almost-always-failing task, or by stalls helping (settling objects)?
4. Does the 2.6x action-count pair at 308 ms correspond to a recovery behaviour, and does it recur at other latencies?
