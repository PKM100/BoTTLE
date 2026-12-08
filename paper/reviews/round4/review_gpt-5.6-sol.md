1. SUMMARY

BoTTLE estimates latency, energy, and dollar cost per successful VLA task on hardware that the user does not own, using a stage-wise roofline model, one-point overhead-aware calibration, and a task-level model incorporating success, chunking, execution mode, and robot-side costs. The paper validates latency transfer on 31 published measurements and studies LIBERO cost rankings; its revised closed-loop experiment now separates latency-induced control perturbations from deadline truncation.

2. VERDICT

VERDICT: Accept — 8/10

3. STRENGTHS

- The paper addresses a concrete deployment question that is poorly served by conventional success-only or single-device latency reporting. The cost-per-success formulation in Section 3.3 usefully exposes the interaction among success rate, action horizon, latency, retries, robot time, and operator time.
- E2 is unusually candid about the limits of analytical performance prediction. The distinction between accelerator-scaled calibration and an additive unexplained residual is clear, and Table 2 reports group-bootstrap intervals, group-averaged error, Jetson-specific error, ablations, and explicit failure cases rather than only a favorable aggregate.
- E3 propagates many important uncertainties and restricts its conclusions to robust winners. The paper also clearly identifies assumptions that are not empirically validated, including the computed rather than measured bill and the comparability of success rates drawn from different evaluation stacks.
- The new action-budget experiment in Table 5 directly addresses the central confound from Round 2. Same-machine stock controls, shared seeds, balanced outcome flips, task-level paired intervals, and the cross-machine stock noise floor make the revised evidence substantially more convincing.
- The revised E4 interpretation is appropriately limited. It no longer claims trajectory identity: it reports 12--18% episode-level outcome flips, only 16--20% exact action-count matches, and uncertainty intervals that explicitly permit losses of approximately 11 and 16 percentage points at 630 and 1,500 ms.
- The prospective T4 result is a valuable negative result. Reporting that the actual fp32 deployment misses the prediction by 36% and flips the real-time decision strengthens rather than weakens the empirical contribution.
- The supplement provides useful provenance, licensing, maintenance, and composition information for both released datasets, and the code/data path from episode logs to the reported tables is inspectable.

4. WEAKNESSES / THREATS TO VALIDITY

- The phrase “mostly through truncation” in the abstract and the corresponding claim that truncation “accounts for most” of the 13-point loss in Section 4.4 are stronger than the reported decomposition supports. At 630 ms the paper reports 80% stock, 76% action-budget, 70% after applying truncation to stalled action counts, and 67% observed. Thus the identified truncation component is 6 points, versus 4 points of control-associated loss and a further 3-point prediction discrepancy. Truncation is the largest identified component, but not literally a majority of the observed 13-point drop.
- The logical wording around Eq. (4) remains slightly imprecise. Preservation of the *distribution* of action counts does not imply that a particular stock episode succeeds under holds “if and only if” its stock action count satisfies the inequality; the observed episode agreement is only 86--100%. The episode-level iff statement requires the stronger counterfactual assumption that the relevant episode’s success and action count are unchanged. Distributional preservation supports the aggregate success-rate calculation, not episode-level identity.
- The action-count evidence in Table 5 is conditional on episodes succeeding in both stock and stalled runs. Consequently, “the distribution of episode lengths [is] unchanged” in Contribution 5 and Section 4.4 should be read as evidence about this matched-success subset, not an unconditional equality of episode-length distributions. The body partly conveys this, but the contribution statement is broader.
- The 1,500 ms action-budget setting is not a pure 280-action comparison for all episodes because robosuite’s 1,000-physics-step horizon stops failing episodes at 240 actions. The paper discloses this and notes that no successful episode required more than 150 actions, so it does not invalidate the success comparison, but it does limit the interpretation of failed-episode dynamics and should remain prominent.
- The 630 ms decomposition combines action-budget runs on the M5 with deadline runs on the T4. The same-machine comparison establishes the main control result, and the cross-machine stock agreement is high, but the exact 80→76→70→67 decomposition is not wholly same-machine. This is disclosed in the limitations and should not be presented as more precise than the constituent sampling variation permits.
- Statistical power remains limited: there are only 10 task-level units, and the 1,500 ms setting has five episodes per task. The paper now reports this honestly and gives uncertainty bounds, so this is a scope limitation rather than a blocking flaw.
- External validity of E4 remains narrow: one model, one static-scene suite, synchronous holds, one execution horizon, and no stale-observation asynchronous control. The Discussion states these limitations appropriately.
- E3 pools residuals from correlated E2 source groups and omits the prospective T4 miss and latency-dependent success correction from its Monte Carlo. The paper explicitly says the robust-winner probabilities may be optimistic; readers should therefore treat the probabilities as sensitivity-analysis outputs rather than calibrated posterior probabilities.

5. ARE THE NEW-THIS-REVISION CHANGES ADEQUATELY APPLIED?

- **Same-machine action-budget experiment:** Yes. Table 5 and Figure 3 provide the missing control needed to separate stalls from deadline exhaustion. The same-machine stock rerun, paired seeds, reported flips, and cross-machine noise floor are appropriate.
- **Rewritten E4 claim:** Yes, with minor wording reservations noted above. “Do not detectably change” is supported; the paper correctly avoids interpreting a nonsignificant result as proof of equality and reports the losses that remain compatible with the intervals.
- **Conditional/distributional truncation treatment:** Substantively yes. The prediction is now presented as a rate-level approximation and its imperfect episode agreement is reported. The remaining “iff” wording should be corrected to distinguish the stronger episode-level invariance assumption from distributional invariance.
- **Thor/4090 attribution and T4 hold:** Yes. The paper explicitly states that the small 182/308 ms deadline changes are not explained by truncation, uses the T4’s 13-step median hold, and reports the matched 308 ms comparison.
- **630 ms decomposition:** Numerically transparent and useful, but “mostly” should be softened because the stated truncation component is 6 of the 13 observed points.
- **Consequence for BoTTLE and deadline corrections:** Yes. The supported range, uncertainty at longer delays, differing E3/E4 episode limits, indicative nature of the correction, and inability to create a new robust winner are all stated.
- **Abstract, contribution, limitations, conclusion, and datasheet:** Largely yes. The central claims are now aligned with the evidence. The abstract’s phrase “from 80% stock” is slightly inaccurate for the 1,500 ms paired subset, whose stock rate is 78%, and the contribution’s episode-length wording should be narrowed.
- **Wrapper/horizon fix:** Adequately disclosed. The 1,000-step cap is reflected in the text and does not appear to alter successful 1,500 ms episodes, although it prevents a literal 280-action budget for some failures.

Overall, the new experiment resolves the previous blocking confound. The remaining issues are presentational qualifications, not reasons to require another experiment.

6. REQUIRED FIXES for acceptance

1. **writing-only:** Replace “mostly through truncation” / “accounts for most” with a quantitatively exact formulation, e.g. that truncation is the largest identified component at 630 ms (6 points), while 4 points are associated with control perturbation and 3 points remain between the aggregate prediction and observation.
2. **writing-only:** Rewrite the sentence introducing Eq. (4) so that episode-level “if and only if” is conditional on unchanged counterfactual success and action count. Separately state that approximate distributional preservation is what justifies its aggregate use.
3. **writing-only:** Narrow “distribution of episode lengths unchanged” to the measured quantity: action-count ratios among episodes successful in both paired runs, together with aggregate success preservation within the reported resolution.
4. **writing-only:** In the abstract, avoid describing all paired baselines as 80%; the 1,500 ms five-episode subset has a 78% stock rate.
5. **writing-only:** Keep the robosuite 1,000-step cap and the cross-machine nature of the deadline/action-budget decomposition visible wherever the 1,500 ms and 630 ms results are summarized.

No new experiment is required.

7. QUESTIONS FOR THE AUTHORS

1. Would you describe the 630 ms result as “truncation is the largest identified component” rather than “mostly through truncation,” given the explicit 6/4/3-point decomposition?
2. Can Eq. (4)’s assumption be split into (i) an episode-level counterfactual invariance condition yielding the iff statement and (ii) a weaker distributional condition yielding only an aggregate-rate prediction?
3. Can the contribution statement specify that the reported episode-length comparison is based on paired episodes successful in both settings?
4. For future releases, do you plan to include hierarchical or source-group-resampled latency residuals in E3 so that robust-winner probabilities preserve the dependence structure documented in E2?
