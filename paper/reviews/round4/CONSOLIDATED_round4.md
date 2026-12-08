# Round 4 — Consolidated

| Model | Verdict | Score | Δ vs R3 |
|---|---|---|---|
| gpt-5.6-sol | Accept | 8 | Minor 7 → Accept 8 |
| gemini-4-argon | Accept | 8 | = |
| claude-sonnet-5.5 | Minor | 7 | = |
| grok-4.7 | Minor | 7 | = |

No reviewer requires a new experiment. All required fixes are writing-only, except Grok's 1500 ms horizon-censoring point, which we fixed with a rerun.

## Convergent fixes (≥2 reviewers), all applied
1. **Overstated invariance.** Raised by GPT, Claude and Grok. Now framed as a non-detection, not equivalence. Added CI half-widths, the 2.6× tail, and narrowed the wording to "success rate and action counts of successful episodes".
2. **"Mostly truncation" not quantified.** Raised by GPT and Claude. Now reads "largest identified component", with an explicit −4/−6/−3 decomposition labelled cross-machine (89/100 agree).
3. **The 1500 ms cell.** Raised by Grok and Claude. It was horizon-censored and compared against the wrong baseline. The wrapper now lifts robosuite's horizon under the action budget, and the uncapped rerun gives 78% vs. 78% matched (Δ 0, CI ±18, flips 4/4); failures run all 280 actions.

## Single-reviewer points, applied
- Grok: truncation counts corrected to 79/79/68/0, 1 truncated at each latency, 78% on the matched Thor 50; "static scene" wording replaced; robot time labelled by setting; robust-winner claim removed.
- Claude: 630/632 ms reconciled; Orin Nano marked marginal real-time.
- GPT: iff made conditional.

## Advisor (claude-opus-5.5)
- Weakest link: no prospective latency test on a new device, and the T4 miss is not folded into E3.
- Roadmap: pre-registered cloud-GPU study, host-CPU throttling, async/stale-observation emulation.
- None of these is required by a referee; they are listed as future work.

STATUS: not converged (2 Minor). All fixes applied → round 5.
