# Semester VIII · External ECG validation and failure analysis

## External cohort eligibility

**Blocked. Zero external patients, records or eligible beats were evaluated.** The closest source on sampling frequency was the MIT-BIH ST Change Database v1.0.0. Its group of 28 exercise-stress and long-term excerpts has beat annotations, but the inspected 360 Hz headers use generic ECG names. The official sources reviewed did not establish native MLII placement, a record-to-patient crosswalk, independence from MIT-BIH Arrhythmia subjects or the full expert annotation provenance. ADC gains appear in the headers, with units implicit. INCART documents patient grouping and a separate source, but uses standard leads at 257 Hz. European ST-T and Long-Term ST use 250 Hz. [ST Change release](https://physionet.org/content/stdb/1.0.0/) · [Official ST Change headers 300](https://physionet.org/content/stdb/1.0.0/300.hea) and [323](https://physionet.org/content/stdb/1.0.0/323.hea) · [INCART](https://physionet.org/content/incartdb/1.0.0/) · [European ST-T header](https://physionet.org/content/edb/1.0.0/e0103.hea) · [Long-Term ST](https://physionet.org/content/ltstdb/1.0.0/)

[Cohort eligibility and provenance](cohort_eligibility.csv) records the release, terms, patient linkage, signal and label assessment for each reviewed source. Candidate review used official metadata and displayed headers. The local environment could not connect to the official header download endpoint, and there are no candidate waveform, annotation payload or file hashes to report. No candidate reached cohort approval. [Protocol v1](protocol_v1.json) · [Blocked run](external-blocked/status.json)

## Internal held-out audit

The saved predictions and tables reproduce the selected unweighted Logistic Regression, patient-grouped CV abnormal F1 **0.576256 ± 0.134002** across five folds, and conditional held-out sensitivity **4,004/6,942 (57.68%)** across nine patients. The CV spread is the sample SD across folds. The selected model was applied unchanged. [Machine-readable audit](audit-milestone8/audit.json)

| Held-out scope | Mapped abnormal expert beats | Matched | Scored | Classified abnormal | False negatives among scored |
| --- | ---: | ---: | ---: | ---: | ---: |
| Patient 212, all abnormal | 1,825 | 1,825 | 1,825 | 10 (0.55%) | 1,815 |
| Patient 232, R | 397 | 397 | 397 | 94 (23.68%) | 303 |
| Pooled R | 2,222 | 2,222 | 2,222 | 104 (4.68%) | 2,118 |

All scored abnormal events in 212 were R beats. Their 1,815 false negatives account for **85.69%** of the pooled R false negatives. R occurred in two of the nine held-out patients. The tables retain the seven patients with zero R support and undefined R recall. The rates match end-to-end abnormal capture for these particular scopes because all mapped abnormal events entered scoring. [Patient 212 by symbol](audit-milestone8/patient_212_by_symbol.csv) · [R by patient](audit-milestone8/r_outcomes_by_patient.csv)

Record 212 replay matched **all 2,748 expert beats to 2,748 detections**, with no unmatched events on either side. Maximum absolute offset for R was **2.78 ms** (one sample). The sole incomplete window was an N beat, leaving **922/923** N beats scored, all predicted normal. The replay separately accounted for 15 non-beat annotations, zero excluded matched beat types and zero feature-contract rejections. All 2,747 saved predictions and event keys matched the replay, with maximum score difference below `1e-14`. Outside 212, R stage totals use the saved recording audits. They establish match and window counts, while row-level timing offsets for unretained events cannot be recovered from a classifier export alone. [Timing](audit-milestone8/patient_212_match_timing.csv) · [Unscored events](audit-milestone8/patient_212_unscored_events.csv)

| Patient 212 R measure | False negatives, n = 1,815 | True positives, n = 10 |
| --- | ---: | ---: |
| Abnormal score, median [IQR] | 0.182 [0.134, 0.236] | 0.597 [0.554, 0.686] |
| Previous RR, median ms | 647.2 | 627.8 |
| Local RR SD, median ms | 26.1 | 40.3 |
| R amplitude, median mV | 1.298 | 1.062 |
| Fixed QRS-region energy, median mV² | 11.463 | 11.353 |
| QRS-region share of total energy, median | 0.547 | 0.455 |

One false negative had a missing previous RR. The other measures shown were complete in these two groups. The full table gives units, missingness and quantiles for pooled R and both contributing patient groups. The window plot selects the lower median score within 212's correctly predicted N, false-negative R and true-positive R groups, breaking ties by detected sample. Original samples, annotation indices, labels and scores accompany the public waveform excerpts. [Full distributions](audit-milestone8/r_feature_and_score_distributions.csv) · [Score plot](audit-milestone8/internal_r_scores.png) · [Window plot](audit-milestone8/internal_212_waveforms.png) · [Window indices](audit-milestone8/representative_windows.csv)

## Interpretation

The directly observed errors arise at the classification stage. The directory describes rate-related RBBB in record 212, which makes rate context and morphology plausible contributors. The selected features summarize amplitudes, energy and RR intervals. They contain no direct QRS-duration measurement. Other explanations include patient-specific signal appearance, differences in label context and training support, or the default operating rule assigning low scores to the learned representation of these beats. Score groups are defined by that same rule, and the feature summaries are observational. Ten true positives in 212 and two R-supporting patients overall limit inference. Distinguishing these explanations would require independently acquired RBBB data with supported patient diversity, verified morphology or interval measurements, and training-only checks of representation and subtype support. [MIT-BIH record 212 directory](https://physionet.org/physiobank/database/html/mitdbdir/records.htm)

The synthetic smoke run verified the loader and stage accounting with 3 records, 2 fixture patient groups, 27 annotated events and 16 scored matched eligible windows. Its metrics describe the fixture mechanics. External sensitivity, specificity, F1, AUROC, AP and end-to-end capture remain unmeasured. The task is offline heartbeat classification. Model outputs do not establish patient diagnosis or future cardiovascular risk. [Fixture status](fixture-milestone8/status.json) · [Reproduction instructions](../../README.md#semester-viii--external-ecg-validation-and-failure-audit)
