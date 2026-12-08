# Round 3 — Idea assessment and roadmap (advisor / area-chair view)

**Paper:** BoTTLE: Predicting the Cost per Successful Task of Robot Foundation Models on Hardware You Do Not Own
**Target venue:** DMLR
**Checked against the repository:** I re-ran `experiments/sim_truncation.py`. Its output matches the paper: 80 successful stock episodes (73–237 actions, median 103), predicted 79/78/68/0% vs observed 77/76/67/0%, per-episode agreement 0.90/0.86/0.87/1.00, and action ratios 0.991/0.989/1.000. The 1,500 ms action-budget run is 5/5. Note that the Thor row's stock baseline on its 50-episode subset is 78%, not 80%. The paper handles this correctly, but Table `tab:sim` does not show it.

---

## 1. Idea quality now

**This is a solid, useful benchmarking-tool paper. It is not yet field-shaping. This round raised the floor, not the ceiling.**

The honest contribution, in order of durability:

1. **An empirical regularity plus a fix.** Published eager-mode VLA latency is mostly time a roofline cannot explain (geometric mean 2.4×). Single-factor calibration therefore fails on Jetson targets, and carrying that time over as an *additive residual* repairs most of the error (49→28% MAPE, 63→28% on Jetson). People will reuse this idea. It is simple, it transfers, and it is supported by a group-level ablation.
2. **An accounting framework**, cost per *successful* task with sync/async, chunking, retries and robot time. The framework is not new in spirit (Kapoor et al. did this for agents), but it is new and correctly applied to VLAs. Its main finding is "which device wins depends on who pays", with compute-only vs robot-billed flips that hold up under Monte Carlo.
3. **A small curated dataset (D1, 31 records) and an episode-level closed-loop log (D2).**
4. **New this round:** under synchronous execution on a quasi-static task, latency's effect on success reduces to a closed-form truncation of stock episode lengths (Eq. `eq:trunc`).

Item 4 settles the round-2 blocker cleanly. It also *narrows* what E4 can claim. The closed loop turned out to be arithmetic, not dynamics. That is the right answer for the paper's internal consistency: E3's synchronous model is vindicated, and deadline success is predictable without simulation. It is a weaker *scientific* result than "latency degrades control" would have been. The impact ceiling is still set by two things the paper does not have:

- a prospective demonstration that the latency predictor's uncertainty is calibrated;
- evidence in the regime where latency should actually matter (async or stale observations, dynamic scenes).

Neither moved this round.

## 2. Did the latest addition earn its keep?

**Yes. It strengthened the thesis and removed the blocker. It also exposed a deeper limit that the paper should own explicitly.**

What landed:
- **The paired-twin design works.** Shared seeds plus near-identical action counts (median ratio 0.99–1.00) are good evidence that zero-delta holds leave the trajectory unchanged. The prediction errors are symmetric (e.g. 7 vs 6 at the T4), which argues against a hidden control effect at the effect sizes this n can detect.
- **Eq. `eq:trunc` is a real, reusable tool.** It has zero fitted parameters, a per-episode test, and agreement within 2 points in every setting. This is the right way to answer "deadline or degradation?".
- **The 4090 logs are complete**, the "Consequence for BoTTLE" paragraph connects E4 back to E3, and the DMLR packaging is appropriate (datasheet, licence, maintenance, broader impact).

What it exposed:
- **The result is close to true by construction.** On LIBERO's static scenes, a robot holding still with a zero end-effector delta while "the scene keeps evolving" is nearly the same as a paused simulator. Reviewers will say E4 now mainly *validates the emulator*. That is still worth reporting, but frame it as such. The scientifically open regime, where the robot acts on stale observations, is exactly the one the paper sets aside ("Eq. does not apply to it").
- **The tool is claimed but not used.** The paper says deadline success "follows in closed form from stock episode lengths", but E3 cannot apply this because published success rates come without episode lengths. The paper's own headline study therefore does not use its new result, not even for SmolVLA, where the authors *have* stock lengths. This is the most visible loose end of the revision.
- **"Without a deadline E3's synchronous model is already correct" extrapolates past the evidence.** The direct test is 1 task, 1 latency, n=5. The trajectory-invariance evidence from the deadline runs does support it, so phrase it as "supported by", not "is".
- **The action-budget estimand is now nearly redundant.** If trajectories are invariant, the remaining action-budget runs add little. Running the remaining 9 tasks is cheap closure, not new science (see §5).

Net: this addition was necessary and well executed. It turns E4 from a liability into a consistency check plus an analytic shortcut. It does not add a new headline.

## 3. The weakest link now

**The latency predictor, which is the paper's core promise ("hardware you do not own"), has never been shown to work prospectively. Its only out-of-sample test missed by 36% and flipped a real-time decision.**

Everything in E3 propagates uncertainty drawn from 32 *retrospective* residuals. That error model has three problems:
- 18 of the 32 residuals come from two GR00T repository groups.
- The method was designed after seeing those data (the paper says so).
- The pool is bounded below by a 1.95× same-device, cross-stack spread that the predictor cannot see.

The one genuinely prospective point, SmolVLA fp32 on a Colab T4, came in at 624 ms against 399 ms predicted. That point is *not* in the Monte Carlo, and it changed a verdict (real-time → not real-time). Its cause is undiagnosed: precision assumption, two-vCPU host prior, or both. Until coverage is shown on frozen, pre-registered predictions, a skeptical reader can treat E3's "robust winners" as robust to a *retrospective* error model only.

The other open items matter less for impact:
- E3 does not fold in Eq. `eq:trunc`.
- E4 covers one model and one suite.
- There is no measured deployment bill.

Each of these is either cheap to close or clearly out of scope. Predictor validity goes to the heart of the title.

## 4. How to improve the idea further

1. **Make "calibrate on your stack" a measured, testable claim.**
   - Run a pre-registered prospective study on rented GPUs with *real* checkpoints (not only the synthetic profiler).
   - Report interval coverage (does the measurement fall inside the stated 80% interval?), not only MAPE.
   - Add the residual's **causal test**: on one GPU, throttle the host (`taskset` to 1/2/4/8 cores, or cap CPU frequency) and show that the residual scales with host speed while the accelerator part does not.
   - This would turn "interpreted as host overhead, untested" into a mechanism and give the σ priors an empirical basis. It is cheap and directly attacks §3.

2. **Make episode lengths the missing data primitive (the DMLR angle).** Eq. `eq:trunc` shows that success rate alone is *insufficient* to predict deployment success under a deadline, and that per-episode action counts are *sufficient* under synchronous execution.
   - Turn this into a data contribution: release stock per-episode action-count logs (D3) for every model with a public LIBERO checkpoint across all four suites.
   - Recommend that benchmark papers report episode-length distributions alongside success rates.
   - This is a data-centric, actionable claim that only this paper can make, and it lets E3 include deadline success for all models.

3. **Move the closed-loop study to the regime where latency is not arithmetic.**
   - Add asynchronous execution with stale observations (the robot keeps executing the previous chunk while inference runs on an observation ℓ old).
   - Ideally add a perturbed or dynamic task variant.
   - Eq. `eq:trunc` then becomes the null model, and the *gap* between it and observed success measures control degradation. That is a clean, novel estimand ("latency-induced control loss beyond truncation") with a built-in baseline.

4. **Precision and stack as first-class axes.** Every cost cell should carry (precision, framework, compile mode, host class). The T4 miss and the 1.95× spread both point to configuration, not hardware, as the dominant uncertainty.

## 5. What extra to build (ordered by impact per effort)

**Status of the round-2 roadmap.**

| Round-2 item | Status |
|---|---|
| 1. Truncation-only predictor | **Done.** This was the highest-value item, and it landed. |
| 2. Action-budget rerun | **Partial.** One task at 1,500 ms only; no 630 ms; Thor still at n=50. |
| 3. Fold p(ℓ) into E3, update T4 cell to measured fp32 | **Not done.** Now the cheapest fix with the most visible effect. |
| 4. Additional closed-loop models | Open |
| 5. Async staleness emulation | Open |
| 6. Prospective latency study | Open; now the most valuable item |
| 7. Dynamic task variant | Open |
| 8. Real-robot bill | Open |
| Precision as an axis | Partial. Acknowledged in text, not in the tables. |

**Prioritized list:**

| # | Item | (a) Hypothesis | (b) Effort | (c) Expected payoff |
|---|---|---|---|---|
| 1 | **Close E3↔E4 for SmolVLA (cheap, high value).** (i) Apply Eq. `eq:trunc` to SmolVLA in E3 using the authors' own stock lengths under a stated deadline. (ii) Replace the T4 cell with the measured fp32 624 ms and add a precision column. (iii) Add the T4 log-residual to the Monte Carlo pool (33 residuals) and report whether any robust winner changes. | Desktop and Thor winners do not change. T4/Orin SmolVLA cells move, and SmolVLA on the T4 becomes non-real-time in the table, not just in the text. | 1 day, no GPU | Removes the "claimed but not used" gap and two stated limitations. Shows the tool consuming its own validation results, which is the behaviour a benchmarking-tool paper should model. |
| 2 | **Host-throttling mechanism test (cheap, high value).** One GPU (Colab T4 or a rented L4). Run SmolVLA and GR00T N1.6 real checkpoints at 1/2/4/8 pinned cores and two CPU frequency caps. | The residual (measured minus roofline) scales roughly with 1/host speed, while the roofline-explained part stays flat. σ priors can then be fitted from a 30-second CPU microbenchmark (`bottle probe --host`). | 2–3 days, under $20 | Turns the additive-residual *interpretation* into a demonstrated mechanism. Replaces hand-set σ priors with measured ones. Likely diagnoses the T4 miss. Strengthens contribution 1 more than any other single item. |
| 3 | **Pre-registered prospective latency study.** Freeze BoTTLE predictions and 80% intervals in a tagged commit. Then measure 8–12 cells with real checkpoints: SmolVLA, π0.5, GR00T N1.6 × T4, L4, A10G, A100/L40S × fp16/fp32. Calibrate from one reference cell per model. | Overhead-aware calibration with measured host priors (from item 2) achieves ≥70% interval coverage and ≤30% MAPE prospectively. | 4–6 days, about $50–100 cloud | Directly addresses the weakest link (§3) and replaces "retrospective validation" with a prospective claim. Adds about 12 self-measured, stack-documented records to D1 (roughly 40% growth). |
| 4 | **D3: stock episode-length logs for all public LIBERO checkpoints.** SmolVLA, π0, π0.5 (LeRobot/openpi), GR00T N1.6, OpenVLA-OFT × 4 suites, with per-episode actions and success. Validate Eq. `eq:trunc` on one more model (e.g. GR00T N1.6, H=8) at one emulated latency. | Eq. `eq:trunc` holds within a few points for a second model with a different H. Long-suite episodes make deadline loss rise sharply for H≤5 models. | 1–2 weeks, about $100–200 GPU | Gives E3 deadline-aware success for every model. Makes "report episode lengths" a data-centric recommendation backed by a released dataset. Fits DMLR's mission especially well. |
| 5 | **Async / stale-observation emulation with Eq. `eq:trunc` as the null model.** The wrapper executes the previous chunk during inference and conditions the new chunk on an observation ℓ old. Optional arms: naive switching vs temporal ensembling or RTC-style blending. | Below ℓ ≈ H/f success matches stock. Above it, success falls *below* the truncation null, and the gap is the first measurement of latency-induced control loss. Blending recovers part of it. | 3–5 days | Re-opens the scientifically interesting question that E4 closed for sync. Grounds E3's "real-time iff ℓ ≤ H/f" empirically. Connects to the real-time-chunking literature. This is the most likely item to produce a new headline. |
| 6 | **Finish the action-budget runs** (remaining 9 tasks at 1,500 ms, n=5 each; optionally 630 ms). | All tasks return to stock success within noise. | A few Colab hours | Closes a stated limitation cheaply and turns "without a deadline E3 is correct" from an extrapolation into a measurement. Low novelty, but cheap insurance against a referee. |
| 7 | **Dynamic task variant** (LIBERO with an object displaced at a random time, or a ManiSkill moving-target task), sync and async. | Once the scene moves during holds, Eq. `eq:trunc` overpredicts success even under synchronous execution. | 1–2 weeks | Shows where the closed-form shortcut stops working. Adds a "scene dynamism" input to BoTTLE. Pre-empts the "LIBERO is too static" objection. |
| 8 | **Moonshot: a measured bill on a real low-cost robot.** SO-101 arm + SmolVLA; policy on Orin Nano vs tethered 4090 vs cloud T4. Log wall-clock, wall-socket energy, and attempts to success over about 100 trials per configuration. | The measured cost per success falls inside BoTTLE's Monte Carlo interval, and the compute-only vs robot-billed ranking flip reproduces on hardware. | 4–8 weeks, about $600–1,000 | Removes "no measured bill", the last structural caveat. Produces the first end-to-end validated VLA cost-per-success number. This is the result that would make BoTTLE the reference tool. |

**Most valuable new items:** 1–3, which are cheap and go straight at the weakest link. **Highest ceiling:** 5 and 8.

## 6. Venue and framing advice

**DMLR is the right venue for a benchmarking-tool paper.** But the *data* side is currently thin: 31 hand-compiled records plus one model's closed-loop logs. DMLR reviewers will ask what makes this a data contribution rather than a modelling paper with a dataset appendix. Strengthen that side with items 3 and 4, which together give D1 plus about 12 prospective records and D3 (multi-model episode-length logs). Add a schema with stack fingerprints and a `bottle submit` path so D1 can grow as a living dataset. The maintenance plan already promises this; make it concrete with a versioned schema and a validation script.

**Title.** Keep the BoTTLE brand and the cost-per-success framing. The current title is good. If the prospective study lands, consider "…on Hardware You Do Not Own: A Benchmark, a Calibration Method, and What Success Rates Leave Out." That signals the data-centric episode-length message.

**Lead finding**, in this order:
1. Eager VLA latency is dominated by time a roofline cannot explain. Transferring that time *additively* is what makes cross-device prediction work (49→28% MAPE; 63→28% on Jetson).
2. The optimal device flips with who pays: compute-only favours the $249 Orin Nano, and robot-billed time favours desktop GPUs. Only rankings that survive the Monte Carlo are reported.
3. Success rate alone cannot predict deployment success under a deadline, but per-episode lengths can, in closed form for synchronous control. *Benchmarks should report them.*

Point 3 is the data-centric hook. Make it the closing message, not a sub-paragraph of E4.

**Positioning strengths.** Lead with methodological hygiene, because it is genuinely above field norms:
- group bootstrap and leave-one-group-out validation;
- reporting only robust winners;
- the explicit 1.95× noise floor;
- paired-seed closed-loop design with a closed-form null.

**Honest negatives to put up front.**
- **The prospective T4 miss** (−36%, decision-flipping) belongs in the abstract or contributions as one sentence ("a prospective check missed by 36% because of a precision/host assumption, which motivates calibrating on the deployed stack"), not only deep in E4. Stating it early turns it into evidence *for* the paper's "calibrate on your stack" thesis, instead of something a referee discovers.
- **E4's scope:** frame E4 as "synchronous latency is a deadline problem, not a control problem, on static tasks", and say plainly that async and dynamic tasks are the open regime.

**Abstract hygiene.** The abstract is long and dense, with about seven numeric claims. Cut it to three findings plus the honest negative, and move the 6-of-9 JAX/eager reordering and the long-vs-spatial ratio to the body.
