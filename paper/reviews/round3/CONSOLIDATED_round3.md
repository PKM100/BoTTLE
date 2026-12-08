# Round 3 — Consolidated review (target: DMLR)

| Reviewer | Round 2 | Round 3 | Δ |
|---|---|---|---|
| gpt-5.6-sol | Major 6 | **Minor 7** | ↑ |
| claude-sonnet-5.5 | Minor 6 | **Minor 7** | ↑ |
| gemini-4-argon | Minor 7 | **Accept 8** | ↑ |
| grok-4.7 | Major 6 | **Minor 7** | ↑ |

No reviewer requires a new experiment. The round-2 blocker (the deadline confound) is judged
resolved at the success-rate level. Every remaining blocker is the same one: wording that claims
too much.

## Convergent fixes (≥2 reviewers)
1. **Narrow "stalls do not change the trajectory"** (GPT, Claude, Grok; Gemini partly). The
   evidence is an aggregate rate match plus a survivor-conditioned action ratio. Restate this as
   "deadline truncation predicts the success loss; we find no additional loss", scoped to
   synchronous SmolVLA on LIBERO-Spatial with holds. Also scope "deadline success needs no
   simulation". *writing* — blocking.
2. **Make Eq. trunc conditional and state the representative hold** (GPT, Grok). It is a
   prediction that holds *if* the action count is preserved; the T4 row uses the 13-step median
   hold. *writing*
3. **Compute Δ and s0/sℓ on matched episodes for the n=5 runs** (Gemini, Grok). *DONE* in
   `sim_analysis.stock_matched`: Thor Δ −2, 1500 ms −78.
4. **Reconcile 624 ms vs 632 ms** (Claude, Grok). *DONE*
5. **Apply or scope s0/sℓ in E3** (Claude, Grok, advisor #1). *analysis*: Eq. trunc gives
   SmolVLA s0/sℓ ≤ 1.01 on desktop, datacenter and Thor, 1.05 on AGX Orin and 1.48 on Orin Nano.
   State which robust-winner claims could move.
6. **Holds are the benign, quasi-static case** (Claude, Gemini). *writing*
7. **Symmetric mismatches need a noise floor** (Claude, Grok Q1). *NEW-EXPERIMENT, recommended*:
   stock replicate with the same seeds (`run_local.sh`).

## Single-reviewer points
- GPT: Monte Carlo pooled residuals may make robust-winner probabilities optimistic. *DONE*
- Claude: 630 ms action-budget run on all 10 tasks. *RUNNING locally (M5/MPS)*; funding wording.
  *DONE (pending the author's confirmation of competing interests)*
- Grok: cite the datasheet in the main text; separate D1's 13 groups from the 8 E2 groups; add a
  T4 footnote to the latency table; define "robot time per success"; report the action-count
  distribution.

## Advisor (claude-opus-5.5)
- **Weakest link:** the predictor has never been tested prospectively, and the T4 miss is outside
  the Monte Carlo. The E3↔E4 link is not used.
- **Roadmap:**
  1. Apply Eq. trunc to E3 for SmolVLA, and add a precision column plus the T4 miss.
  2. A CPU-throttling test of host overhead.
  3. A pre-registered prospective study on rented GPUs.
- **Framing for DMLR:** release per-episode length logs; "success rates alone can't predict
  deadline success; episode lengths can."

## STATUS
Not converged: 3× Minor, 1× Accept. Writing fixes plus two cheap local runs (the 630 ms
action-budget run on all tasks, and the stock replicate) should close it.

## Post-round update (applied before round 4)
- New experiment (local, Apple M5/MPS, deterministic): same-machine stock rerun + action-budget runs at 182/308/630 ms (n=100 each) and 1,500 ms (n=50).
  Paired Δ vs same-machine stock: 0, 0, −4 [−11,+3] (p=0.47), +2 [−16,+20]. Flips balanced (6/6, 7/7, 9/5, 4/5). Cross-machine stock noise floor: 96/100 agreement (2/2).
- An earlier n=5 630 ms action-budget run (66%) was reproduced bit-for-bit; its first 5 episodes are simply harder (the n=10 run gives 76%).
- E4 rewritten: "stalls perturb episodes but do not detectably change success"; Eq. trunc made conditional and distributional; 630 ms decomposition 80→76→70 (pred)→67 (obs); Thor drop not attributed to truncation; s0/sℓ for E3 scoped; robot-time definition; action-ratio distribution; benign-case caveats.
- Wrapper fix: action-budget episodes end at robosuite's physics horizon instead of crashing.
