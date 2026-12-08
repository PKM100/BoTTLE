1. SUMMARY

The paper presents BoTTLE, an open-source framework for predicting VLA latency, energy, and cost per successful robotic task on hardware that the user does not own, using a stage-level roofline model, one-point calibration, and a task-level cost model. Its empirical contributions include cross-device validation on 31 published measurements, a LIBERO cost study with uncertainty propagation, and a closed-loop SmolVLA experiment showing that success under a fixed deadline is largely predictable from stock episode lengths.

2. VERDICT

VERDICT: Minor Revision — 7/10

3. STRENGTHS

- The paper addresses a practically useful data-centric benchmarking problem and releases a tool, a curated latency dataset, episode-level simulation logs, and a datasheet rather than only reporting a modeling result.
- E2 is unusually candid about its retrospective nature, correlated source groups, uneven group sizes, software-stack noise, and the failure mode of additive-residual calibration. The group bootstrap, group-averaged MAPE, per-group appendix, and ablations make the 28.1% result substantially more convincing than a flat average over 32 dependent pairs would be.
- E3 avoids presenting fragile point-estimate rankings as definitive. The Monte Carlo analysis includes predictor residuals, success uncertainty, horizon uncertainty, prices, utilization, amortization, robot cost, operator cost, and network delay, and marks only winners exceeding a stated probability threshold.
- The revised E4 directly addresses the central Round-2 confound. Table 4's observed deadline success is very close to the stock-length prediction at every setting (79/78/68/0% predicted versus 77/76/67/0% observed), and the 86--100% paired episode agreement with approximately symmetric mismatches is strong evidence that deadline exhaustion explains nearly all of the aggregate drop.
- The paper separates deadline and action-budget estimands, reports the limited action-budget evidence honestly, and explicitly limits E4 to one model, one suite, synchronous holds, and small per-task samples.
- The prospective T4 result is valuable negative evidence: the measured deployment misses the fp32 prediction by 36% and reverses the real-time decision. Reporting this miss strengthens the paper's credibility and practical message.
- The new DMLR formatting, broader-impact statement, disclosures, licensing statement, maintenance plan, and separate datasheet are appropriate and useful.

4. WEAKNESSES / THREATS TO VALIDITY

- E4 overstates what the evidence establishes. The paragraph titled “Stalls delay the trajectory; they do not change it,” Contribution 5, the abstract, the “Consequence for BoTTLE” paragraph, and the conclusion use causal or universal language (“leaves the policy's trajectory unchanged,” “if and only if,” and “without a deadline ... success is unchanged”). Equal action counts among episodes that succeed in both conditions do not establish equal trajectories, and conditioning on joint success excludes precisely the episodes on which degradation could appear. The only direct action-budget isolation is task 0 with 5 episodes, an easy task with 100% stock success. The full-suite deadline results show that deadline arithmetic is an excellent predictor of aggregate success; they do not by themselves prove absence of control degradation without a deadline.
- Equation 6 is exact only under the assumption that the stock trajectory and its action requirement are preserved. It should therefore be presented as a prediction under a trajectory-invariance assumption, not an unconditional “if and only if.” This distinction matters because holds advance the simulator and repeat the gripper command while the scene continues evolving.
- The T4 measured setting inserts a call-specific measured hold, whereas the truncation replay uses a single approximately 632 ms latency (13 hold steps). Thus Equation 6 is not literally replaying the measured call-by-call hold sequence for this row. The excellent 68% versus 67% result remains useful, but the approximation should be stated in E4/Table 4 rather than implied to be exact.
- Table 4's Wilson intervals treat episodes as independent even though episodes are nested in ten tasks. The caption discloses this and the primary differences use task-level resampling, so this is not blocking, but readers should not interpret the Wilson intervals as accounting for task heterogeneity.
- E3 pools 32 residuals from eight correlated groups when drawing prediction errors. The paper discloses this, but the simulation can still overweight the two GR00T groups and understate model/source-level uncertainty. A group-resampling sensitivity analysis would be preferable; absent that, robust-winner probabilities should remain explicitly conditional on this residual model.
- The validation data are small and opportunistic: 31 measurements, 32 transfer pairs, only eight transfer-eligible source groups, and 18 Jetson-target pairs, with two GR00T groups supplying most pairs. The paper handles this responsibly, but the method's generalization to unseen software stacks and model families remains uncertain.
- E3 combines success rates from different codebases and evaluation settings. This is acknowledged in Discussion, but it limits the interpretation of cross-model cost rankings more than within-model device rankings.
- The title and some introductory phrasing can be read more broadly than the demonstrated scope: energy validation remains weak (39% leave-one-out MAPE after calibration, including 126% for SmolVLA), and no end-to-end deployment bill is measured. These caveats are present, but latency prediction is materially better supported than energy or dollar prediction.

5. ARE THE NEW-THIS-REVISION CHANGES ADEQUATELY APPLIED?

- **Truncation analysis:** Adequately applied and responsive to the Round-2 blocker. Shared seeds, stock-twin replay, per-episode agreement, symmetric mismatch counts, and the new Predicted column make a persuasive case that the observed deadline-success curve is predominantly truncation arithmetic. The remaining issue is wording: the evidence supports “deadline exhaustion explains nearly all observed aggregate loss,” not the stronger claim that trajectories are unchanged.
- **Direct action-budget check:** Honestly reported, including that it covers only task 0 and five episodes. It is useful corroborating evidence but is too narrow to establish full-suite, no-deadline invariance. This does not require another experiment if the claim is narrowed accordingly.
- **Complete RTX 4090 logs:** Adequately applied. The row now covers all ten tasks and reports the paired difference as -3 points with a task-bootstrap interval of -9 to +2.
- **Consequence for BoTTLE paragraph:** The useful operational consequence is valid under an explicit invariance assumption: stock episode-length distributions can predict deadline success cheaply. The unconditional statement that E3 is “already right” without a deadline is stronger than the current action-budget evidence and should be qualified.
- **DMLR presentation and datasheet:** Adequately applied. The paper has the requested structural elements, and the supplement documents composition, provenance, intended uses, licensing, and maintenance.

6. REQUIRED FIXES for acceptance

1. **writing-only:** Narrow the E4 claim everywhere it appears (abstract, Contribution 5, E4 heading/body, Discussion, and Conclusion). State that the results show deadline truncation predicts the observed aggregate success loss within two percentage points and that the data are consistent with little additional control degradation. Do not claim that trajectories are unchanged or that no-deadline success is unchanged across LIBERO-Spatial based on one task and five action-budget episodes.
2. **writing-only:** Recast Equation 6 explicitly as a conditional prediction: if holds preserve a stock trajectory's required policy-action count, then it meets deadline \(T\) exactly when the inequality holds. Clarify that the observed action-count ratios and paired agreement test this assumption only indirectly.
3. **writing-only:** State that the T4 truncation prediction uses the median measured latency/13-step hold rather than each call's varying measured hold, and describe 68% versus 67% as an approximation based on that representative hold.
4. **writing-only:** In the Monte Carlo paragraph or limitations, explicitly say that robust-winner probabilities are conditional on pooling pair-level residuals and may be optimistic because source-group correlation is not preserved in the draws.

No new experiment is required for acceptance if these claims are narrowed. A full multi-task action-budget run would strengthen the paper, but it is not necessary for the paper's principal E1--E3 contributions or for the narrower conclusion that deadline arithmetic explains the observed E4 curve.

7. QUESTIONS FOR THE AUTHORS

1. For the T4 row, did the stock-length replay use a fixed 13-step hold for every chunk, or the recorded call-by-call hold sequence? The code and table appear to use the former.
2. Beyond action count, did the logs preserve state/action trajectories that could quantify divergence between stock and emulated twins before truncation? If not, please avoid the phrase “trajectory unchanged.”
3. How sensitive are E3's robust-winner probabilities to drawing one residual per source group (or hierarchically by group) rather than sampling the 32 pair residuals uniformly?
4. Will the submitted artifact tag the exact dataset/code revision used to generate the tables, as promised in the datasheet?
