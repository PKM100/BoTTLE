# Round 5 — Idea assessment and roadmap (senior advisor / area chair)

Reviewer: claude-opus-5.5
Scope: quality and potential of the idea, not accept/reject. I read `main.tex` in full, every `\input` table (`sim.tex`, `sim_actbudget.tex`, `cost.tex`, `success.tex`, `latency.tex`, `transfer.tex`, `groups.tex`, `local.tex`, `dataset.tex`), `e1.tex`, the datasheet and the appendices. I spot-checked the new rerun against the code and data. `bottle_libero_eval.py` sets `inner.horizon = max(inner.horizon, 10_000)` under the action budget. In `libero_sim_episodes_local.txt`, every failed `sweep-1500ms-actbudget` episode is recorded as `1120:0:280`, which is 280 actions plus 840 hold steps, so failures now run the full budget. `sim_truncation.json` reproduces 78% vs 78% on the matched 50 episodes, 84% episode agreement, a median action ratio of 0.99 with p10/p90 of 0.92/1.06, and a maximum ratio of 1.28. The table and text match the data.

---

## 1. Idea quality now

**This is a solid, honest benchmarking-tool paper. It is not yet a field-shaping framing, and the last two rounds have not moved its ceiling.** The work since Round 2 has been defensive. Each round removed an overclaim or a confound, and the paper is now one of the more carefully hedged VLA systems papers I have read. But hedging raises the floor (reviewers can't reject it), not the ceiling (people won't build on it).

The honest contribution, in order of durable value:

1. **An empirical observation with a mechanism-shaped fix.** Published eager VLA latency is mostly time a roofline cannot explain: a geometric mean of 2.4x the roofline, with 13 of 31 cases within 2x. That residual transfers across devices additively, not multiplicatively. Single-factor calibration therefore gets worse on Jetsons (63% MAPE), while the additive form gets 28% (CI 19–36), against a 1.95x measured spread between software stacks for the same model and device. This is the most quotable and most reusable finding. Most of the gain comes from the additive form itself (32.8%). The host prior adds only about 5 points.
2. **A curated, grouped, cited dataset (D1) of 31 batch-1 VLA latencies**, plus an episode-level closed-loop dataset (D2) with shared seeds that allows paired re-analysis. These are small but rare, and they fit DMLR well.
3. **Cost per successful task as the unit of comparison.** The Monte Carlo layer reports only robust winners, and it yields a clean qualitative result: the cheapest device flips from the $249 Orin Nano to a desktop GPU once robot time is billed. This result is intuitive once said, but nobody had quantified it for VLAs.
4. **A latency-emulation harness for LIBERO, plus a closed-form truncation rule.** The harness separates deadline loss from control loss. The result is a non-detection in the benign regime: synchronous holds, a quasi-static scene, and a fresh observation after every hold.

What it is not, yet: validated prospectively, validated against a measured bill, or tested in the regime where latency is expected to hurt (asynchronous execution, stale observations, dynamic scenes). Those three gaps set the ceiling. Nothing in Round 5 touched them.

**Has the ceiling moved?** Slightly, in credibility only. The E4 story is now internally consistent: a censoring artifact was removed, and the claims are non-detections with CIs. That makes E4 citable as a correct small result. It does not make E4 a finding that changes what anyone does.

---

## 2. Did the latest addition earn its keep?

**Yes as a repair, neutral for the thesis, and it exposes a deeper limit.**

- **The repair is real.** The old 1,500 ms action-budget cell was horizon-censored: failures ended near 240 actions, and the cell was compared against the wrong baseline. The uncapped rerun, on the same seeds against the matched 50 stock episodes, gives 78% vs 78%, Δ 0, 4/4 flips, and every failure running 280 actions. I verified this in the raw episodes. The confound is gone, and the Round 4 blocker is closed.
- **It is neutral for the thesis.** "Stalls don't change success in the benign case" was already the reading at 182/308 ms with ±5–6 points. Adding a ±18-point non-detection at 1,500 ms is consistent with that reading, but it cannot strengthen it. A CI half-width of 18 points on 50 episodes is compatible with anything from "no effect" to "a loss you would care about". The per-task swings are large: task 5 goes from 0/5 to 3/5 and task 9 from 5/5 to 2/5. They show that the 1,500 ms cell is mostly re-randomization noise measured with a coarse instrument.
- **The deeper limit it exposes: the benign case is close to null by construction.** During a hold, the arm is still, objects settle under physics, nothing moves on its own, and the policy gets a fresh observation before acting. That is nearly identical to pausing the simulator, which is the stock condition. A null was the expected outcome. The rerun confirms that the harness measures what it claims, but it also shows that synchronous LIBERO-Spatial cannot falsify E3's additive-stall model. The only E4 effect with a large size is the deadline effect, and that effect is arithmetic (Eq. trunc). The interesting question, whether latency degrades control when the robot acts on stale observations, is untouched.
- **The reframing of the text landed.** All of these changes are correct and do not need more work:
  - non-detection rather than equivalence;
  - explicit half-widths;
  - "no equivalence margin set";
  - the decomposition at about 630 ms (80 → 76 → 70 → 67), labelled as cross-machine;
  - "the largest identified component";
  - the conditional truncation rule;
  - the corrected counts (79/79/68/0, one truncation, 78% on the matched 50);
  - the reconciled 624/630/632 ms figures;
  - "only marginally" real-time on Orin Nano;
  - the removed robust-winner claim.

  I see no remaining blocker in E4 as scoped. Do not spend another round on its wording.

- **Cost of the addition.** E4 now takes roughly 40% of the experimental text, and much of it is qualification. The marginal return on E4 prose is now negative. Each extra hedge dilutes the E2 finding, which is the paper's best idea.

---

## 3. The weakest link now

**The core promise, "predict cost per success on hardware you do not own", has never been tested prospectively. Its only out-of-sample test missed by 1.56x and flipped a decision.**

E2 is retrospective: 32 pairs from 8 correlated groups, two of which contribute 18 pairs, and the method was designed after seeing the data. That is acknowledged. The one genuinely prospective check is SmolVLA on a Colab T4. The prediction was 399 ms in fp32 (281 ms as assumed in E3), the measurement was 624 ms, and the miss flipped E3's real-time verdict. The paper handles this honestly. But a reader who takes the title at its word sees the following:

- Validation: a retrospective MAPE of 28%.
- Prospective evidence: n = 1, and it fails outside the typical error.
- The miss is excluded from the Monte Carlo error distribution.
- The cost layer has never been compared with a measured bill.

Everything downstream depends on this predictor: the robust winners, the device ranking that flips by cost regime, and the Orin Nano feasibility claim. E4's nulls do not help here, because they validate the success side of cost per success, not the latency side. Until a small set of preregistered predictions is checked on devices the author did not use to design the method, the title claims more than the evidence supports.

Second-weakest link, for the record: E4 tests only the regime where a null is expected (see §2).

---

## 4. How to improve the idea further

Two routes raise the ceiling. A third reframes it.

**Route A — Make the predictor prospectively credible (most important, cheap).**
- **Preregister predictions.** Commit `bottle estimate` outputs for N (model, device, precision, stack) configurations to git, with a hash and timestamp, *before* measuring.
- **Measure real checkpoints, not synthetic blocks**, on rentable GPUs. Use the same stack (LeRobot SmolVLA, openpi π0.5 PyTorch, Isaac-GR00T N1.6), batch 1, at both fp32 and bf16. Candidate devices: Colab T4/L4/A100, and RunPod/Lambda A10G, 4090 and H100. Calibrate on one device and predict the rest.
- **Report prospective MAPE with a group bootstrap**, and fold the result, including the T4 miss, into E3's Monte Carlo residual pool.
- **Make precision and stack explicit Monte Carlo factors** rather than footnotes. The T4 miss was a precision assumption failure, and the noise-floor analysis says the stack dominates.

This route converts "retrospective, designed after seeing the data" into "prospective, preregistered", for tens of dollars.

**Route B — Test the regime where latency should matter.**
- **Asynchronous execution with stale observations.** The policy is queried on observation *t* and its chunk executes at *t + ℓf*, while the robot keeps executing the previous chunk. LeRobot ships async inference, and real-time chunking or inpainting-style methods (π0 RTC, bidirectional decoding) are natural baselines. This is where success should fall as ℓ exceeds H/f, and it is the regime E3's "async is real-time iff ℓ ≤ H/f" bullet silently assumes is free.
- **A non-quasi-static perturbation.** Use the LIBERO variants with moving or pushed objects, or apply a scripted object drift during holds. This tests the "nothing moves on its own" caveat directly.
- **Generality.** Add a second model with a different horizon (GR00T N1.6 or π0.5, H = 8 or 5) and LIBERO-Long, where 520-step limits and long tails make deadlines bind.
- **Equivalence rather than non-detection.** Preregister a ±10-point margin and run a powered two one-sided test (TOST). About 50 episodes per task at the setting of interest suffices, which is an overnight job on the M5 because runs are bit-reproducible.

**Route C (framing) — Latency tolerance as a benchmark axis.**
Report a "latency-tolerance curve" per policy: success vs emulated ℓ under sync, async and deadline settings, summarized as ℓ₅₀ (the latency at which success halves) or the area under the curve. That turns BoTTLE from a cost calculator into a *benchmark dimension VLA papers would report*, the way robustness-to-corruption became a standard axis in vision. This is the field-shaping version of the idea. The harness already exists.

---

## 5. What extra to build (prioritized by impact per effort)

| # | Item | (a) Hypothesis | (b) Effort | (c) Expected payoff |
|---|------|----------------|------------|---------------------|
| 1 | **Cheap, high value: put the known miss into the uncertainty.** Add precision (fp32/bf16) as a sampled Monte Carlo factor for checkpoints shipped in fp32. Add the T4 SmolVLA log-residual to the error pool, or run a sensitivity row with it. Report which robust winners survive. | Robust winners (GR00T N1.6 on 5090/4090/T4/Thor, OFT on H100) survive a fatter error tail, while the T4 real-time verdicts do not. | Hours | Removes the most obvious inconsistency: a known failed prediction that sits outside the stated uncertainty. |
| 2 | **Preregistered prospective validation on rented GPUs** (Route A). 3 real checkpoints × 4–5 cloud GPUs × 2 precisions, predictions hashed before measurement, and the same stack per model. | Overhead-aware MAPE stays ≤ 35% prospectively, and global calibration again fails cross-precision and cross-host. | 2–4 days, about $30–80 of GPU time | **Largest credibility jump available.** It answers the weakest link directly and grows D1 with controlled, same-stack records. |
| 3 | **Asynchronous / stale-observation E4** (Route B) on the existing M5 harness. Sweep ℓ around H/f = 500 ms, with and without a simple RTC-style chunk blend. | Unlike sync holds, async success falls once ℓ > H/f, and blending recovers part of the loss. | 3–5 days | Turns E4 from a benign-case null into a positive finding, and tests E3's async real-time rule rather than assuming it. |
| 4 | **Powered equivalence test for sync holds.** Preregister a ±10-point margin and run 50 episodes per task at 630 ms (and stock) on the M5. | TOST concludes equivalence within ±10 points at 630 ms. | 1–2 overnight runs | Upgrades "cannot exclude 11 points" to a positive bounded statement. This is exactly the residual Round 4 and 5 reviewers keep circling. |
| 5 | **Second model plus LIBERO-Long in E4.** GR00T N1.6 (H = 8) or π0.5 (H = 5), sync holds and deadline, Spatial and Long. | Eq. trunc transfers across models. Long-suite deadline losses begin at lower ℓ because the tails of stock episode lengths sit near the limit. | ~1 week (mostly environment setup) | Removes the "one model, one suite" scope limit, and makes the closed-form deadline rule a general tool rather than a SmolVLA anecdote. |
| 6 | **Community submission pipeline for D1.** Add `bottle probe --submit` with a JSON schema, required stack and precision fields, a CI validator, and a versioned leaderboard page. | A living dataset grows faster than one author can curate, and it settles the noise-floor question with real distributions per (model, device). | 3–5 days | DMLR reviewers value maintenance and extensibility. This converts a 31-row table into infrastructure. |
| 7 | **Moonshot: a measured bill on a real robot.** An SO-100/SO-101 arm (LeRobot, about $250) running SmolVLA on a pick-and-place task, with compute on (i) the M5 laptop, (ii) a Jetson Orin Nano Super, and (iii) a cloud GPU over the network. Measure wall time, energy (inline power meter), success and retries, and compare with BoTTLE's predicted cost per success, both sync and async. | Predicted cost per success falls within the Monte Carlo interval, and the compute-only vs robot-billed device flip reproduces on hardware. | 2–4 weeks, about $600–900 | Closes the "no measured bill" limitation, which no competitor has done for VLAs. This is the version of the paper people would cite as *the* reference for VLA deployment cost. |
| 8 | **Moonshot (framing): a LIBERO-Latency benchmark.** Latency-tolerance curves (ℓ₅₀, AUC) for 5+ public VLAs under sync, async and deadline settings, released as a leaderboard and a harness flag. | Latency tolerance ranks policies differently from stock success. Chunked or flow models tolerate more than single-step decoders. | 3–6 weeks of compute (CPU/MPS feasible) | Field-shaping. It creates a new axis that model papers would report and makes BoTTLE the standard harness. |

**Status of prior roadmap items:**
- *Done:*
  - the action-budget control, now uncapped and same-seed;
  - non-detection framing with CIs;
  - the quantified truncation decomposition;
  - the conditional truncation rule and corrected counts;
  - the T4 prospective latency check (incidental, and reported honestly);
  - robot time per success, labelled by setting;
  - removal of the E3 robust-winner claim under a deadline.
- *Still open and now most valuable:* prospective, preregistered latency validation (#2); folding the known miss and precision into the Monte Carlo (#1); async/stale-observation E4 (#3).
- *Still open, lower priority than before:* a second model or suite (#5), and the real-robot bill (#7), which remains the moonshot.
- *Deprioritize:* any further E4 wording work and further decomposition of the 630 ms loss. The resolution of the instrument is exhausted.

---

## 6. Venue and framing advice

**DMLR is the right venue.** The paper's assets are a benchmarking tool, a curated measurement dataset with a datasheet, a reproducible harness with episode-level data, and an honest account of a predictor's limits. That is DMLR's remit. A robotics venue (CoRL/RA-L) would demand real-robot results, which is item #7. A systems venue (MLSys) would demand a stronger predictor and real-checkpoint profiling, which is item #2. Submit to DMLR now. Hold #2 and #3 for a fast revision cycle, and #7 and #8 for a follow-up paper.

**How to frame it:**
- **Title.** The current title promises prediction on unowned hardware, which is the weakest-validated part. Either keep it and add item #2 before submission, or shift the emphasis. Options:
  - *"BoTTLE: Cost per Successful Task for Robot Foundation Models, and Why Their Latency Doesn't Scale with the Accelerator"*
  - *"Host Overhead, Not FLOPs: Predicting the Cost per Successful Task of VLA Policies Across Devices"*

  The second puts the best finding first.
- **Lead finding.** "Eager VLA latency is dominated by a residual that transfers additively across devices. Treating it multiplicatively makes Jetson predictions worse than not calibrating at all." This is surprising, actionable, and well supported (8/8 groups, CI, noise floor). Cost per success is the application, not the headline.
- **Second finding.** "Who pays determines the device." The cheapest device flips from Orin Nano to a desktop GPU once robot time is billed. Present it as robust-under-uncertainty, which the Monte Carlo design earns.
- **E4's role.** Present it as a *tool contribution plus a scoped result*: "a hardware-free latency-emulation harness; in the benign synchronous regime it detects no control loss (±6 points to 308 ms), and deadline loss follows a closed-form rule". Compress E4 by about a third. Move the cross-machine decomposition and the flip and action-ratio details to an appendix, and keep one sentence on the non-detection margins in the main text. Cut the abstract's E4 sentence to roughly 40 words. The abstract currently carries eight E4 numbers.
- **The honest negative, used as a strength.** Put the T4 miss in the main narrative, not just §E4: "the one prospective prediction missed by 1.56x because the deployed checkpoint ran in fp32; prediction is only as good as the deployment assumption". Together with the 1.95x stack noise floor, it argues for BoTTLE's "calibrate on the deployed stack" recommendation. A paper that shows its own prediction failing, and why, is more trustworthy than one with only retrospective fits.
- **Stop iterating on reviews.** Four review rounds have converged on Minor/Accept with no remaining E4 blocker. The remaining value lies in new evidence (#1–#3), not in new prose.
