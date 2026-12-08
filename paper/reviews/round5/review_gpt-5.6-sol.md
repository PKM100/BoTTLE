1. SUMMARY

The paper introduces BoTTLE, a framework that combines overhead-aware cross-device latency prediction with success rates, execution horizons, energy, and deployment costs to estimate cost per successful robot task on hardware not owned by the user. It validates the latency transfer method on published measurements and studies, through closed-loop LIBERO simulation, when synchronous inference stalls alter task success versus merely consume a deadline.

2. VERDICT

VERDICT: Accept — 8/10

3. STRENGTHS

- The paper addresses a concrete data-centric deployment problem that is poorly served by latency-only VLA comparisons. The task-level formulation in Section 3 connects latency, chunking, success probability, retries, energy, and robot/operator time in a useful and reproducible way.
- E2 is unusually candid about the limitations of retrospective validation. It reports source-group bootstrap intervals, group-averaged error, per-group results, software-stack spread, and a clear failure mode for additive residual transfer rather than presenting only aggregate MAPE.
- The distinction between spec-only, globally calibrated, constant-residual, and host-prior variants in Table 2 makes the empirical contribution of the additive form interpretable.
- E3 propagates many important uncertainties rather than over-interpreting close point estimates. The manuscript also explicitly acknowledges that pooling residuals across correlated source groups can make robust-winner probabilities optimistic.
- E4 now cleanly distinguishes deadline-budget and action-budget estimands. The uncapped 1,500 ms rerun resolves the main confound from Round 2: failed action-budget episodes do execute all 280 policy actions rather than terminating near 240 because of robosuite's physics horizon.
- The revision reports non-detections as non-equivalence results, gives uncertainty intervals, and explicitly states the losses that remain compatible with the data. This is materially more honest than claiming that latency has no control effect.
- The paper exposes important negative results: software-stack effects can dominate roofline scaling, a prospective T4 measurement misses sufficiently to flip a real-time verdict, and individual closed-loop episode outcomes are unstable even when aggregate success is similar.
- The artifact description, provenance table, episode-level release, licensing statement, and maintenance plan are appropriate for DMLR's data-centric scope.

4. WEAKNESSES / THREATS TO VALIDITY

- E2 remains a small, highly structured retrospective dataset: 31 measurements, only 8 transferable source groups, and 18 of 32 ordered pairs from two GR00T groups. The group bootstrap and per-group table mitigate this, but the headline 28.1% MAPE should not be read as broad prospective accuracy across VLA stacks.
- The host-speed priors are coarse and the residual's proposed host/framework mechanism is not directly measured. Section 3 correctly limits the empirical claim to additive transfer, but terminology such as “overhead-aware” may still encourage a stronger mechanistic interpretation than the evidence supports.
- E3 combines success rates from different implementations and evaluation protocols. The manuscript discloses this in the setup and limitations, but it remains a major source of uncertainty not represented by the Beta posteriors, which only model finite-trial uncertainty within each reported evaluation.
- E3's Monte Carlo pools E2 residuals from correlated groups and excludes the prospective T4 miss. The paper appropriately warns that winner probabilities may be optimistic; consequently, the cost rankings should be viewed as scenario analysis rather than external validation of deployment choices.
- E4 covers one policy, one suite, synchronous holds, and quasi-static scenes. Its encouraging aggregate result cannot be generalized to asynchronous control, independently moving objects, physical robots, or other action-chunk policies. The paper now scopes this limitation adequately.
- Table 5's action-count ratios condition on episodes that succeed in both paired runs. This is a selected subset, so it supports only the stated descriptive claim about jointly successful episodes, not general trajectory preservation.
- The 630 ms decomposition combines M5 action-budget trajectories with Colab deadline outcomes. The manuscript labels this cross-machine and reports 89/100 agreement, but “largest identified component” is slightly too causal: the 6-point arithmetic truncation term and 3-point residual are not cleanly identified causal components under different machines and perturbed trajectories.
- In E4, the sentence “balanced flips mean the success rate is preserved” is marginally stronger than the surrounding inference. Balanced observed flips yield an unchanged point estimate; with the reported intervals and no equivalence margin, preservation is not established.
- The 1,500 ms action-budget result has only five episodes per task and a ±18-point interval. It is useful as a stress-test non-detection, but supplies little positive evidence that very long stalls preserve aggregate control performance.

5. ARE THE NEW-THIS-REVISION CHANGES ADEQUATELY APPLIED?

- **Uncapped 1,500 ms rerun:** Yes. The setup documents lifting robosuite's horizon, Table 5 uses the matched 50 stock episodes, and the released records show 50 stalled episodes with all failures reaching 280 actions. The reported 78% versus 78%, four flips each way, and ±18-point interval are internally consistent.
- **Non-detection framing and CI half-widths:** Yes. The abstract, contribution list, E4 results, consequence, and limitations consistently avoid equivalence language and state what losses remain unexcluded. The one sentence about the rate being “preserved” should be softened, but this is not a substantive blocker.
- **Quantified 630 ms decomposition:** Substantially yes. The 80→76→70→67 sequence is reported, the M5/Colab cross-machine caveat is explicit, and “largest identified component” replaces the earlier sweeping truncation explanation. I recommend calling it an arithmetic attribution rather than an identified causal decomposition.
- **Conditional truncation rule and corrected counts:** Yes. Equation 5 is explicitly conditional on preserved outcome and action count, followed by an aggregate justification. The 79/79/68/0 predictions, matched 78% result at 308 ms, and one truncated stock success at 182/308 ms are correctly and clearly stated.
- **Narrowed wording and remaining corrections:** Yes. The paper narrows the episode-length/action-count claim, reports the 2.6× tail, defines the benign quasi-static case, labels robot time by setting, withdraws the E3 ranking-survival claim, reconciles 630/632 ms, and describes Orin Nano as only marginally real-time.

Overall, the Round 5 revision resolves the remaining empirical blocker. The residual issues are presentational and scope-related, not reasons to require another experiment.

6. REQUIRED FIXES for acceptance

1. **writing-only:** Replace “balanced flips mean the success rate is preserved” in E4 with “balanced observed flips leave the point estimate unchanged” (or equivalent), retaining the non-equivalence caveat.
2. **writing-only:** Rephrase the 630 ms “largest identified component” language as “largest component in this cross-machine arithmetic attribution” or similarly avoid suggesting causal identification.
3. **writing-only:** In the Table 5 caption or surrounding text, make explicit that the action-count distribution is conditional on success in both paired runs, not representative of all episodes.

No **NEW-EXPERIMENT** fix is required for acceptance.

7. QUESTIONS FOR THE AUTHORS

1. Could the released CLI surface a warning when a prospective deployment configuration lies outside the empirical precision/software-stack regime represented in the E2 residual distribution?
2. Would the authors consider reporting sensitivity of E3 robust-winner probabilities to a group-level residual resampling scheme, even if only in the artifact, given the acknowledged optimism from pooled pair residuals?
3. For the 630 ms decomposition, can the terminology be changed from “identified component” to “attributed component” to match the cross-machine design?
