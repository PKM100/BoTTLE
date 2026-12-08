# Round 4 — Idea assessment and roadmap (Claude Opus 5.5, senior advisor / AC view)

I read `main.tex` in full, including the `\input` tables (`sim.tex`, `sim_actbudget.tex`, `cost.tex`, `success.tex`, `latency.tex`, `transfer.tex`, `groups.tex`, `dataset.tex`, `e1.tex`) and the datasheet. I also spot-checked the new numbers against `experiments/results/sim_truncation.json` and `experiments/data/libero_sim_episodes_local.txt`. The new E4 numbers in the paper match the released data: paired deltas, flips, action ratios, the 96/100 stock agreement and the 80→76→70→67 decomposition. One extra analysis I ran myself on the released episodes is reported in §2 because it changes how the flips should be read.

---

## 1. Idea quality now

**Verdict: a solid, unusually careful DMLR benchmarking-tool paper. It is not yet a field-shaping framing, and this revision did not move the ceiling. It moved the floor.**

The round-2/3 blocker is resolved. "Stalls delay the trajectory; they do not change it" has become "stalls perturb episodes but do not detectably change the success rate." That claim is now measured with the right estimand (an action budget on the same machine and the same seeds), and its resolution is stated honestly (±6 points up to 308 ms; up to 11 and 16 points not excluded at 630 and 1,500 ms). I see no remaining correctness blocker in E4.

**The honest contribution, in order of durable value:**
1. **An empirical regularity and a fix.** Published eager VLA latency is dominated by time a roofline cannot explain (geometric mean 2.4×). Transferring that time *additively* rather than multiplicatively is what makes cross-device prediction work: 48.8→28.1% MAPE overall, and 63→28% on Jetson targets. This is the most reusable idea in the paper. It is still retrospective, comes from 8 source groups, and was designed after seeing the data.
2. **A metric and tool (cost per successful task) with disciplined uncertainty reporting.** It reports only Monte Carlo-robust winners and gives an explicit 1.95× software-stack noise floor. Its headline decision insight is that the cheapest device flips once robot time is billed. That insight is a property of the cost model, not of the predictor, so it is robust but somewhat expected.
3. **A closed-loop result.** For synchronous control on a quasi-static task, latency is a *deadline* problem, not a *control* problem. Deadline success then follows in closed form from stock episode lengths. Within its scope this is clean and useful. Its data-centric corollary is the most quotable sentence the paper could own: *success rates alone are insufficient; benchmarks should release per-episode lengths.*
4. **D1 (31 latency records) and D2 (paired episode logs).** These are useful but thin as data contributions.

**Why the ceiling has not moved.** Field-shaping would need one of three things:
- (a) the "hardware you do not own" predictor shown to work *prospectively*;
- (b) a regime where latency *does* change success, measured and modelled (asynchronous execution, dynamic scenes);
- (c) a measured end-to-end bill.

This round deepened (3) inside the benign regime. That was necessary to close the blocker, but it is defensive work. The paper's riskiest promise is still in its title, and it still rests on 32 retrospective pairs plus one prospective test that missed by 36%.

## 2. Did the latest addition earn its keep?

**Yes, as insurance. It is neutral-to-slightly-positive for the thesis, and it exposes a deeper limit: statistical resolution is set by the number of tasks, not episodes.**

What it bought:
- It cleanly separates deadline loss from control loss. The 630 ms decomposition (80→76 from stalls alone →70 with Eq. trunc on stalled lengths →67 observed) is the best paragraph in E4. It answers the round-2 question quantitatively instead of rhetorically.
- Same-machine, bit-for-bit reproducible reruns plus a cross-machine stock floor (96/100) is a methodological standard that most VLA papers do not meet. It is worth highlighting.
- E3's synchronous model ("latency adds Cℓ, success unchanged") now has direct closed-loop support up to 308 ms per chunk. Because of that, the s0/sℓ scoping for E3 (1.01 / 1.05 / 1.48, unable to create a new robust winner) is defensible.

What it exposed:
- **The flips are partly seed-determined, not full re-randomization.** I compared observed flip rates against the rate expected if each stalled episode were an *independent* redraw at its task's success rate. Using the released per-episode logs:

  | Latency | Observed flips | Expected under independent reseed |
  |---|---|---|
  | 182 ms | 12% | 19% |
  | 308 ms | 14% | 20% |
  | 630 ms | 14% | 24% |
  | 1,500 ms | 18% | 24% |

  So holds sit roughly two-thirds of the way from the numerical floor (4%) to full reseeding. Hard initial states stay hard: task 4 fails on seeds 1, 3 and 4 in stock and at 182, 308 and 630 ms. The paper's phrase "re-randomizes individual episodes" therefore slightly overstates the effect. A better phrasing is "partially re-randomizes; outcome is dominated by the initial state." Reporting this bracket (floor 4%, independent-reseed ceiling about 20%) is a two-line addition, and it makes the flip statistic interpretable.
- **There is no placebo for the 12–18% flips.** The cross-machine floor (4%) measures numerics on near-identical trajectories, not sensitivity to *any* small perturbation. A 1-step hold, or 1e-4 observation noise, would show whether the flip rate carries any latency signal or is generic chaotic sensitivity. The rise from 12% to 18% with latency is the only possible latency signal in it.
- **Power is capped by 10 tasks.** Episode pairing only buys partial correlation, so CIs shrink with tasks, not episodes. The way to tighten "losses up to 11/16 points not excluded" is more tasks (40 across the four suites, or LIBERO-90), not more seeds.
- **Tails hide behind the p10/p90 summary.** One 308 ms episode needed 2.58× stock's actions (task 3, episode 0: 230 vs 89). Reporting the max, or the share above 1.25×, is cheap and pre-empts a referee.
- Abstract and contribution 5 summarize the deltas as "0 to −4". The 1,500 ms delta is +2, so use "−4 to +2".

Net: the addition closed the last correctness gap and showed that the E4 line of work has reached diminishing returns in its current regime (sync, static, one model, one suite). More effort there buys precision, not impact.

## 3. The weakest link now

**The latency predictor, the paper's core promise ("hardware you do not own"), is still validated only retrospectively, and E3's uncertainty model excludes the one prospective failure.**

- E2's 32 residuals come from 8 groups, 18 of them from two GR00T repository groups, and the method was designed after seeing them.
- The only prospective test (SmolVLA fp32 on a T4) missed by 36% (624 vs 399 ms). It flipped a real-time verdict and lies outside the error distribution E3 samples.
- The T4 cell in Table `tab:latency` still shows 281 ms, with a footnote.
- The host-overhead mechanism behind the additive residual is asserted and fits the data, but it has never been tested by manipulating the host.

Four rounds of review were absorbed by E4. Meanwhile the title claim has had no new evidence since round 1. A DMLR referee who reads "Predicting … on Hardware You Do Not Own" and then finds n=1 prospective with a decision-flipping miss will treat that as the paper's real limitation, and they will be right. Secondary weak link: for DMLR, the data contribution (31 hand-compiled records) is small relative to the framing.

## 4. How to improve the idea further

1. **Turn retrospective into prospective (highest leverage).** Pre-register predictions and 80% intervals in a tagged commit. Then measure real checkpoints on cheap cloud GPUs across fp16/fp32, calibrating from one reference cell per model. Report interval coverage, not just MAPE. If coverage is ≥70%, the title claim is earned. If it fails, the paper becomes "calibrate on your stack, and here is how wrong it gets." That is a still-publishable, more honest story.
2. **Demonstrate the mechanism by manipulating the host.** Pin cores and cap CPU frequency on one GPU. If the residual scales with 1/host speed while the roofline part stays flat, contribution 2 goes from a fitted regularity to a mechanism. The hand-set σ priors can then be replaced by `bottle probe --host`. This probably also explains the T4 miss (Colab's two vCPUs).
3. **Leave the benign regime on purpose.** Asynchronous execution with stale observations, and scenes that move during holds, are where latency *should* change success. They are also where cost per success becomes non-separable (success depends on ℓ). Use Eq. `eq:trunc` as the explicit null. Success below the null is the first clean measurement of latency-induced control loss. That would be a new headline, and it connects BoTTLE to the real-time-chunking line of work (RTC, temporal ensembling, bidirectional decoding).
4. **Make the data side a living benchmark.** Use a versioned schema with stack fingerprints (framework, compile mode, precision, host CPU, power mode), a `bottle submit` validator, and per-episode-length logs (D3) for every public LIBERO checkpoint. That converts "31 records" into infrastructure, which is what DMLR rewards.
5. **Reframe precision and stack as first-class axes, not footnotes.** The T4 lesson ("a prediction is only as good as its assumption about how the model is deployed") is the paper's most transferable insight. Put a precision/stack column in the latency and cost tables.

## 5. What extra to build (ordered by impact per effort)

**Status of my round-3 roadmap:**

| Round-3 item | Status |
|---|---|
| #6 Finish action-budget runs | **Done**, and extended to all 10 tasks at 182/308/630/1,500 ms on the same machine |
| #1 Close E3↔E4 | **Partially done.** s0/sℓ computed and scoped for E3. The T4 cell is not replaced, the T4 residual is not in the Monte Carlo pool, and there is no precision column. |
| Honest-negative framing | **Partially done.** The benign case is stated. The T4 miss is still absent from the abstract, and the abstract got longer rather than shorter. |
| #2 Host throttling | Open |
| #3 Prospective study | Open |
| #4 D3 episode-length logs | Open |
| #5 Async | Open |
| #7 Dynamic scenes | Open |
| #8 Real-robot bill | Open |

**Newly most valuable:** #3 (prospective study) and #2 (host throttling), because they target the weakest link and E4 no longer does. Cheap E4 hygiene (placebo, more tasks) is also worth doing.

| # | Item | (a) Hypothesis | (b) Effort | (c) Expected payoff |
|---|---|---|---|---|
| 1 | **Fold the T4 miss into E3 (cheapest, high value).** Replace the T4 SmolVLA cell with the measured fp32 624 ms, mark it not real-time, and add a precision column. Add the T4 log-residual to the Monte Carlo pool (33 residuals). Also run a leave-one-group-out or group-block Monte Carlo so between-group correlation is preserved. Report whether any robust winner changes. | No desktop or Thor winner changes. T4 and Orin SmolVLA cells move, and robust-winner probabilities drop a few points under block resampling. | ½–1 day, no GPU | Removes two stated limitations. Shows the tool consuming its own validation. Pre-empts "your Monte Carlo is optimistic." |
| 2 | **E4 hygiene: placebo plus more tasks (cheap, free on the M5).** (i) A placebo arm: 1-step hold, or 1e-4 observation noise, at stock budget. (ii) Report the flip bracket (4% numerical floor; about 20% independent-reseed expectation; observed 12–18%) and the action-ratio max. (iii) Run action-budget 308 and 630 ms on all 40 LIBERO tasks (Spatial, Object, Goal, Long) at 5 seeds each. | The placebo already flips about 10–12%, so flips are generic sensitivity, not a latency effect. With 40 tasks the 630 ms CI tightens to about ±5–6 points and stays centred near 0. Long-suite truncation under the deadline is large. | 2–3 days of laptop compute | Converts "losses up to 11 points not excluded" into a tight bound, and generalizes beyond one suite. Long-suite deadline losses also give E3's "long horizons dominate" a closed-loop counterpart. |
| 3 | **Host-throttling mechanism test.** One GPU (T4 or L4). Run real SmolVLA and GR00T N1.6 checkpoints at 1/2/4/8 pinned cores and two CPU frequency caps. Ship `bottle probe --host` to fit σ. | The residual scales roughly as 1/host speed while the roofline part is flat, and a fitted σ for the Colab host explains most of the 36% T4 miss. | 2–3 days, <$20 | Turns contribution 2 from a regularity into a mechanism. Replaces hand-set priors. Diagnoses the only prospective failure. |
| 4 | **Pre-registered prospective latency study.** Freeze predictions and 80% intervals in a tagged commit. Measure 10–15 cells: SmolVLA, π0.5 and GR00T N1.6 × T4, L4, A10G and A100/L40S × fp16/fp32. Calibrate from one reference cell per model. | Overhead-aware calibration with measured σ reaches ≤30% MAPE and ≥70% interval coverage prospectively. | 4–6 days, $50–100 cloud | **Directly addresses the weakest link.** Earns the title. Grows D1 by about 40% with stack-documented self-measurements. This is the single most important item for acceptance-to-impact conversion. |
| 5 | **Async / stale-observation emulation with Eq. `eq:trunc` as the null.** The robot executes the remaining actions of the previous chunk while the next is computed, conditioned on an observation that is ℓ old. Arms: naive switch, temporal ensembling, and RTC-style blending. | Success matches stock for ℓ ≤ H/f. Above it, success falls *below* the truncation null, and blending recovers part of the gap. | 3–5 days | The first measured latency-induced control loss. Grounds E3's "real-time iff ℓ ≤ H/f" empirically. Most likely item to produce a new headline. |
| 6 | **D3: episode-length logs for all public LIBERO checkpoints plus a second E4 model.** SmolVLA, π0/π0.5 (LeRobot), GR00T N1.6 and OpenVLA-OFT × 4 suites, with per-episode actions and success. Validate Eq. `eq:trunc` on GR00T N1.6 (H=8) at one emulated latency. | Eq. `eq:trunc` transfers to a second model and horizon. Models with H≤5 lose far more under deadlines on Long. | 1–2 weeks, $100–200 GPU | Gives deadline-aware success for every E3 model. Makes "report episode lengths" a data-centric recommendation backed by a released dataset, which is ideal for DMLR. |
| 7 | **Living-dataset infrastructure.** A versioned D1 schema with stack fingerprints, a `bottle submit` validator, CI that recomputes E2 tables on every merged record, and a public leaderboard page. | External contributors add records, and the E2 error estimate becomes a continuously updated number. | 2–3 days | Moves the artifact from "appendix table" to "benchmark infrastructure." Strongest single signal to DMLR's data-centric reviewers. |
| 8 | **Moonshot: a measured bill on a real low-cost robot.** SO-101 arm with SmolVLA on Orin Nano vs a tethered 4090 vs a cloud T4. Log wall-clock time, wall-socket energy and attempts to success over about 100 trials per configuration, sync and async. | The measured cost per success falls inside BoTTLE's interval, and the compute-only vs robot-billed ranking flip reproduces on hardware. | 4–8 weeks, about $600–1,000 | Removes "no measured bill." Produces the first validated VLA cost per success. This would make BoTTLE the reference tool and could support a follow-up venue paper on its own. |

**Minimum set for a strong DMLR acceptance:** items 1 and 2 (about 1 week, near-zero cost). **Set that moves the ceiling:** items 3 and 4, then item 5.

## 6. Venue and framing advice

**DMLR is the right venue.** Benchmarks, benchmarking tools and carefully curated measurement data are squarely in scope, and the paper's statistical hygiene matches DMLR's values. The risk is that reviewers see a modelling-and-tool paper with a small dataset appendix. Counter that by foregrounding the data artifacts and the protocol (items 2, 6 and 7), not by adding more modelling.

**Title.** Keep it, but only if item 4 lands. Without prospective evidence, consider softening it: "BoTTLE: Estimating the Cost per Successful Task of Robot Foundation Models Across Hardware." With item 4, keep "on Hardware You Do Not Own."

**Lead findings, in this order:**
1. **Eager VLA latency is mostly not accelerator time.** Transfer the unexplained part additively (49→28% MAPE; 63→28% on Jetson). Calibrate on the deployed stack, because the stack alone spans 1.95×.
2. **The cheapest device depends on who pays.** Compute-only favours the $249 Orin Nano; once robot time is billed, desktop GPUs win. Report only rankings that survive the uncertainty.
3. **For synchronous control, latency is a deadline problem, not a control problem.** Deadline success follows in closed form from stock episode lengths, so *benchmarks should release per-episode lengths*. This is the data-centric hook. Make it the closing message.

**Rebalance the paper.** E4 now takes roughly as much space as E2 and E3 combined, because three review rounds pulled it there. Compress it:
- one table (merge the deadline and action-budget results);
- the 630 ms decomposition;
- the truncation rule;
- move the paired-statistics details to an appendix.

Give the space back to E2/E3 and the prospective results.

**Abstract.** It grew this round (about ten numeric claims). Cut it to the three findings above plus one honest negative. Move the 6-of-9 JAX/eager reordering, the 2.4–4.3× long/spatial ratio and the per-latency deltas to the body. Change "0 to −4" to "−4 to +2" wherever it remains.

**Positioning strengths.** Lead with methodological hygiene, because it is above field norms:
- group bootstrap and leave-one-group-out validation;
- only Monte Carlo-robust winners reported;
- an explicit software-stack noise floor;
- paired-seed, bit-for-bit reproducible closed-loop runs, with a closed-form null and a same-machine control.

**Honest negatives to put up front, not bury:**
- **The prospective T4 miss (−36%, decision-flipping).** Give it one sentence in the abstract or contributions, framed as evidence for "calibrate on your stack and precision." Stated early it supports the thesis; found late by a referee it undermines it.
- **E4's scope.** Synchronous, quasi-static, one model, one suite, 10 tasks. Asynchronous execution and dynamic scenes are the open regime where latency should change success, and BoTTLE's separable cost model would then need ℓ-dependent success.
