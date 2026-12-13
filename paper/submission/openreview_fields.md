# DMLR OpenReview submission — field values

## Title
BoTTLE: Predicting the Cost per Successful Task of Robot Foundation Models on Hardware You Do Not Own

## Abstract (plain text)
Vision-language-action (VLA) models are usually compared by task success rate, and occasionally by inference latency on one GPU. Neither answers the deployment question: what does one successful task cost on a given device? Answering it today requires owning every candidate device. We present BoTTLE (Benchmark of Task-level Total Latency & Energy), an open-source framework and CLI that (i) predicts per-call VLA latency and energy on unowned hardware from a per-stage roofline model, (ii) calibrates it with a single measurement on any available device, and (iii) converts the result into time, energy and dollars per successful episode, accounting for action chunking, synchronous vs. asynchronous execution, retries and robot-side costs. Validating against 31 published latencies of eight VLA variants on nine devices, we find that published eager-mode latencies are dominated by time a roofline cannot explain (geometric mean 2.4x the roofline); a naive single-factor calibration therefore worsens transfer to Jetson devices (63% MAPE). Overhead-aware calibration, which transfers the unexplained time as an additive residual rather than scaling it with accelerator throughput, reduces cross-device error to 28% MAPE (95% CI 19-36%, resampling source groups), against a measured software-stack spread of up to 1.95x for the same model and device. Applying BoTTLE to LIBERO with Monte Carlo uncertainty propagation, we show that (a) anchoring pi0 on a JAX-compiled rather than an eager measurement reorders latency rankings on 6 of 9 devices but leaves the cheapest model per success unchanged, (b) counting compute only, a $249 Jetson Orin Nano is the cheapest device with probability >0.99 for every model that fits, although only GR00T N1.6 is real-time on it, and only marginally, but once robot time is billed desktop GPUs win, and (c) the long-horizon suite costs 2.4-4.3x more per success than the spatial suite. A closed-loop simulation that emulates device latency shows that, for synchronous SmolVLA (one policy, one LIBERO suite, 10-action chunks), stalls perturb individual episodes but do not detectably change the success rate from 182 to 1,500 ms per chunk (paired differences of 0, 0 and -4 points from 80% stock at 182, 308 and 630 ms, and 0 from a matched 78% at 1,500 ms, on the same seeds; none significant, with no equivalence margin set: CIs are +/-5-6 points at 182/308 ms, -11 to +3 at 630 ms and +/-18 at 1,500 ms). Under a 14 s task deadline, success falls to 67% at 630 ms and 0% at 1,500 ms, with truncation the largest component of the loss, and a closed-form rule predicts it within 2 points from stock episode lengths alone. BoTTLE runs on a laptop or free Colab GPU and requires no hardware purchase.

## PDF
paper/main.pdf

## Keywords
vision-language-action models, benchmarking, inference latency, roofline model, cost per success, edge deployment, closed-loop simulation

## Supplementary material
paper/submission/BoTTLE_supplement.zip  (datasheet.pdf, released datasets D1/D2, README, LICENSE)
Code & data: https://github.com/PKM100/BoTTLE  (tag v1.0-dmlr)

## Changes since last submission
N/A — new submission; not previously submitted to DMLR.

## Previous DMLR submission URL
(leave blank) / N/A

## Expanded version of a previously published paper?
No. The work has not been published at any conference, workshop or journal.

## Competing interests
The author declares no competing interests. This work was carried out independently, on the author's own time and personal equipment (a personal laptop and Google Colab), and received no external funding. It is not affiliated with or sponsored by the author's employer (Microsoft).

## Human subjects reporting
Not applicable. The work involves no human subjects, no personal data and no human-annotated data; all data are compiled from public papers, model cards and simulation runs.

## Conflicts of interest / action editors
No recent collaborations with DMLR action editors. (Microsoft listed as a domain conflict in the OpenReview profile.)

## Co-author consent
Sole author — confirmed.

## Signature / author statement
Typed full name: Prashanth Kumar Murali. Confirm: the author bears all responsibility in case of violation of rights; datasets and code are released under Apache-2.0; data are hosted on GitHub and maintained by the author.
