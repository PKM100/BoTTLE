# Round 5 — Consolidated

| Model | Verdict | Score | Δ vs R4 |
|---|---|---|---|
| gpt-5.6-sol | Accept | 8 | = |
| claude-sonnet-5.5 | Accept | 8 | Minor 7 → Accept 8 |
| gemini-4-argon | Strong Accept | 9 | Accept 8 → 9 |
| grok-4.7 | Accept | 8 | Minor 7 → Accept 8 |

Verdict history:

| Round | Verdicts |
|---|---|
| R1 | 3× Major 5, Minor 7 |
| R2 | Major 6, Minor 6, Minor 7, Major 6 |
| R3 | Minor 7, Minor 7, Accept 8, Minor 7 |
| R4 | Accept 8, Minor 7, Accept 8, Minor 7 |
| R5 | all Accept (8, 8, 9, 8) |

No referee requires a new experiment. All four independently verified the uncapped 1500 ms rerun (78% vs. 78%, flips 4/4).

## Polish applied after round 5 (writing-only)
- "Success rate is preserved" changed to "point estimate unchanged / not detectably changed", with CIs up to ±18 (GPT, Claude, Grok).
- The 630 ms decomposition is labelled an arithmetic attribution, not a causal identification, and the −3 residual is described as within noise (GPT, Claude). The 89/100 figure is now described as prediction-vs-deadline agreement (Grok).
- The action-count statistic is stated as conditional on success in both runs, and the range is corrected to 91–97% (GPT, Claude, Grok).
- The abstract and contribution 5 now state the scope (one policy, one suite, 10-action chunks), the CI half-widths, and that no equivalence margin was set (Claude, Grok).
- A stale Setup parenthetical about the 1000-step horizon was removed. The 1-task `sweep-1500ms-actbudget` stub was removed from `libero_sim_episodes.txt`, and the datasheet now names both data files (Grok).

## Advisor (claude-opus-5.5): future work, not blocking
1. Fold the T4 miss and the precision gap into the E3 Monte Carlo.
2. A pre-registered cloud-GPU prediction study.
3. Async/stale-observation emulation.
4. A sized equivalence test at 630 ms.
5. A real SO-100 measurement.
Framing advice: lead with the overhead-dominance finding.

STATUS: **CONVERGED.** All referees Accept and no new experiment is required. Stop iterating.
