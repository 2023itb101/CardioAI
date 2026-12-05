---
name: cardioai-risk-research
description: Advance CardioAI from its NHEFS risk baseline through linked ECG validation, explainable risk estimates, agent orchestration, offline reinforcement learning, and the final raw ECG sensor integration. Use for planning, implementing, or verifying CardioAI risk research milestones.
---

# CardioAI personalized cardiovascular risk research

Start with the repository's `AGENTS.md` and the latest roadmap and verification entries in `PROGRESS.md`. Use them to determine current status and honor the user's requested scope. All project paths below are relative to the repository root.

## Anchor the requested work to the evidence

- For real longitudinal risk results, read `results/longitudinal/nhefs/FINDINGS.md`, then the relevant audit, metrics, and analysis plan. The existing endpoint is first documented HF-related hospitalization within 3,650 days, with death as a competing event. Milestone 16 compared a development-only recalibration on a previously examined historical temporal holdout. The upper group and Brier score improved, while the overall mean moved farther from observed incidence. That comparison remains exploratory.
- For heartbeat detection, CNN classification, or signal quality, read the matching section of `PROGRESS.md` and its artifacts. MIT-BIH beat labels support beat-level classification. Real future-risk evaluation requires patient-linked outcomes over time. Keep the two outputs clearly labeled, including in the demo.
- Distinguish completed implementation, fictional smoke tests, historical real-data results, and independent validation. Update the claim if the population, endpoint, or horizon changes. Prefer a reproducible limited result when a data prerequisite is missing.

## Route by milestone

| Milestone | Work and evidence |
| --- | --- |
| 17. Does ECG add predictive value? | Verify authorized same-patient linkage between a baseline ECG available by the index date and the future outcome. Audit lead, units, sampling or measurement protocol, missingness, coverage, follow-up and event counts before modeling. Compare clinical-only and clinical-plus-ECG on identical eligible patients, splits and horizons. Use paired discrimination, calibration and Brier comparisons with uncertainty. Report feasibility and the specific missing prerequisite if the link cannot support the experiment. |
| 18. Independent validation | Verify cohort independence and endpoint/input compatibility. Evaluate the frozen model and any frozen probability mapping as recorded alternatives, using clinical-site, patient and temporal separation as applicable. Report outcome counts, censoring, discrimination and calibration with uncertainty. Reserve independent data for any subsequent model update evaluation. |
| 19. Explainable AI and agent | Explain the actual risk estimate from the chosen model at its stated horizon. Check that explanations reflect the scored input and computation, especially when competing mortality affects cumulative incidence. Present missing inputs, model version and abstention reasons. Keep orchestration traceable and separate from changes to the risk model. |
| 20. Offline RL and final demo | Define the observation state, measurement actions, reward, action cost and stopping condition. Compare with a rule-based policy on disjoint replay episodes. Audit action support and leakage from future outcomes. If logs cannot evaluate unobserved actions, use a clearly labeled simulator for that experiment. Keep the research policy focused on sensing actions such as accepting a usable ECG, requesting a repeat, or gathering a missing measurement. Clinical intervention policies require their own data and study. |
| 21. Raw sensor integration | Keep sensor work after the offline demo. Verify raw timestamps, sample rate, lead, units/gain, clipping and dropped samples before comparing against offline replay. Compare fixed and signal-adaptive preprocessing using real recordings or labeled stress replays. Keep the notch optional on DC-powered hardware and distinguish buffered offline zero-phase processing from streaming. |

Reuse existing implementations first. For example, `train_nhefs_risk.py` and `recalibrate_nhefs_risk.py` are the public-data risk entry points. `train_ecg_augmentation.py` provides the ARIC-oriented paired study workflow. `experiment_rl.py` and `research_demo.py` contain earlier research prototypes with limits described in their project docs.

## Implement and close the slice

1. Record the endpoint, prediction horizon, eligible population, split and evaluation criteria before comparing alternatives. Verify inputs and permissions from official sources. Use cached data where possible and keep patient-level exports local.
2. Keep preprocessing, feature selection, model fitting and calibration inside development data. Reuse frozen artifacts and preserve the original comparison. Use a focused test and a smoke run, then the authorized real-data run if its prerequisites are met.
3. Verify generated files, counts and metrics from saved outputs. Report denominator, missingness, negative findings, and test results. Update `PROGRESS.md` and the relevant README or study notes with practical commands and the actual remaining blocker or next milestone.
4. In the demo, keep clinical inputs, ECG compatibility, risk estimates, explanations and measurement decisions visible as distinct steps. When presenting findings, name the patient population, endpoint and time horizon. Explain model associations as model behavior and present the system as a research prototype.
