# NHEFS historical heart failure hospitalization study

## Data and endpoint

This analysis uses public CDC NHANES I Epidemiologic Follow-up Study (NHEFS) data. It links vital and tracing, baseline medical history, baseline exam and facility stay abstracts by NHANES I sequence ID. The target is first documented post-baseline hospital admission with ICD-9-CM 428 in any of ten diagnosis fields, before death and within documented observation. Same-day duplicates collapse to one admission. Same-day event and death without ordering are indeterminate. The code refers to heart failure (HF), and an abstract can mention it as a secondary diagnosis.

The baseline cohort requires a known exam date, age 25?74, an explicit negative response to the HF history item, and a dated completed first-wave interview. Records with a dated qualifying admission at or before baseline or unresolved death chronology are excluded. The vital file contains 14,407 participants. Of those, 6,913 link to the detailed medical history and 5,186 meet baseline eligibility rules. Across the facility files, 34,127 rows were abstracted hospital records and 12,565 facility rows had no abstract. There were 2,887 qualifying abstract rows representing 2,886 distinct patient admission dates before cohort and horizon restrictions. [CDC NHEFS files](https://wwwn.cdc.gov/nchs/nhanes/nhefs/#Public_Use_Data_Files_and_Documentation) ? [Baseline exam and history](https://wwwn.cdc.gov/Nchs/Nhanes/nhanes1/default.aspx) ? [1992 vital/tracing codebook](https://wwwn.cdc.gov/nchs/data/nhefs/1992vital.pdf) ? [1992 facility codebook](https://wwwn.cdc.gov/nchs/data/nhefs/1992hcfs.pdf)

## Analysis sequence

1. The original plan used the first follow-up interview with 365-day and 1,825-day horizons. It required 50 development events. Only 2 and 28 development events were observed, respectively. Neither model was fitted. [Original plan](analysis_plan.json) ? [First-wave audit](first_wave_only/cohort_audit.json)
2. The 3,650-day exploratory plan was recorded before checking held-out outcome support. Development met the thresholds, but the 1974?75 held-out group had zero patients observed event-free for 3,650 days under first-wave-only follow-up. No first-wave-only model was fitted. [Exploratory plan](exploratory_plan.json)
3. An amendment documented before fitting extended observation through consecutive dated completed follow-up interviews. The 1986 wave applied to participants aged 55?74 at baseline, then the 1987 and 1992 waves were considered. Follow-up stops at the first applicable gap. The event, horizon, model and split were retained. Since evaluation follow-up support motivated this amendment, the result is an exploratory temporal evaluation within the same source cohort. [Follow-up amendment](followup_amendment.json)

## Real-data results

Training used the 1971?73 exams and evaluation used the 1974?75 exams, with no participant overlap. A single evaluation participant was excluded for unresolved event/death ordering. The clinical predictors were age, recorded sex, systolic and diastolic blood pressure, pulse, and current cigarette use. Smoking status was missing for 1,132 of the development participants and 1,014 of the evaluation participants. Missing values were imputed using development medians.

| 3,650-day outcome | Development | Evaluation |
| --- | ---: | ---: |
| Documented HF-related admission | 80 | 72 |
| Competing death | 305 | 187 |
| Right-censored | 15 | 123 |
| Observed event-free through horizon | 2,171 | 2,232 |
| Total | 2,571 | 2,614 |

| Metric | Clinical model | Constant training-incidence baseline |
| --- | ---: | ---: |
| Time-dependent IPCW AUROC | 0.8463 | 0.5000 |
| IPCW Brier score | 0.02659 | 0.02714 |

The fixed-model patient bootstrap yielded a 95% AUROC interval of 0.8075?0.8812 from 300 valid replicates. Held-out mean prediction was 2.83% and the observed cumulative incidence was 2.79%. The mean hides substantial miscalibration. Among 294 participants in the highest training-defined score group, the mean predicted probability was 4.48% and observed incidence was 11.66%. In the lowest group the values were 1.91% and 0.14%. The model ranked risk in this historical cohort, while absolute estimates deviated in both directions. [Counts and hashes](cohort_audit.json) ? [Metrics](metrics.json) ? [Calibration](calibration.csv)

## Reproduction and limits

```powershell
.\.venv\Scripts\python.exe train_nhefs_risk.py --download
.\.venv\Scripts\python.exe -m pytest -q
```

A cached run can omit `--download`. The `--first-wave-only` option writes the feasibility audit to a separate subdirectory and exits with status 2 because the support criteria fail. The regular run saves a local checkpoint under the ignored `data/longitudinal/nhefs_models/` path and verifies exact prediction parity after reload.

The analysis is unweighted and restricted to participants with documented history and follow-up. Missing abstracts, changes in medical care since the 1970s, incomplete early observation, and informative censoring could affect performance and incidence estimates. The endpoint measures documentation of HF-related hospital stays. Adjudicated acute decompensated heart failure, broader cardiovascular disease onset, and outcomes measured by a live ECG sensor require separately defined studies. ECG and reinforcement learning were outside this clinical baseline. A contemporary external cohort would be needed to assess transferability and absolute risk calibration. The CDC supplied the public data. The analysis and interpretations are CardioAI?s.

## Calibration challenge and research question

The original temporal evaluation showed strong ranking and a large absolute risk error at the upper end. Time-dependent AUROC was 0.8463. The highest development-defined score bin contained 294 held-out participants and 34 qualifying admissions. Mean predicted 10-year risk was 4.48%, while the Aalen-Johansen observed cumulative incidence was 11.66%. The lowest bin averaged 1.91% predicted against 0.14% observed. Overall predicted and observed averages were close, so their agreement concealed errors at both ends.

This raises a testable question: can a single development-only probability correction reduce the historical holdout's absolute prediction error while preserving the event-risk ranking? The training cohort had 80 qualifying events. Milestone 16 therefore compares one simple correction against the frozen baseline, reports negative as well as positive results, and keeps independent validation as a separate research requirement. [Calibration plan](recalibration/analysis_plan.json)

## Milestone 16 - Development-only recalibration

The experiment fitted a fixed-horizon logistic risk mapping using five development folds. All 2,571 development participants received one held-out fold prediction. There were 16 qualifying events in each fold's validation patients. The original model's full-development checkpoint was then scored on the 2,614 later-exam evaluation participants. The original and adjusted predictions were evaluated in the same groups. The original model, cohort, predictors and 3,650-day endpoint were frozen.

| Historical evaluation | Original | Recalibrated | Observed |
| --- | ---: | ---: | ---: |
| Overall mean risk | 2.83% | 2.32% | 2.79% |
| Lowest-score group mean risk | 1.91% | 0.49% | 0.14% |
| Highest-score group mean risk | 4.48% | 7.72% | 11.66% |
| IPCW Brier score | 0.02659 | 0.02599 | |
| Time-dependent IPCW AUROC | 0.8463 | 0.8463 | |

The recalibrated minus original Brier difference was -0.000604 (95% paired bootstrap interval -0.000994 to -0.000275, 300 valid resamples). The upper group improved and still underestimated risk by 3.94 percentage points. The cohort mean also shifted from slight overestimation to underestimation. The positive mapping slope retained the original ranking. These results support further study of the mapping, with contemporary independent data needed to assess transferability. The study used the historical holdout to motivate this experiment, and the resampling interval is conditional on both fitted models.

```powershell
.\.venv\Scripts\python.exe recalibrate_nhefs_risk.py
```

[Analysis plan](recalibration/analysis_plan.json) | [Metrics](recalibration/metrics.json) | [Fitted mapping](recalibration/mapping.json) | [Paired bins](recalibration/calibration_bins.csv) | [Calibration plot](recalibration/calibration.png) | [Project roadmap](../../../PROGRESS.md#semester-viii-roadmap-after-the-nhefs-baseline)

## Milestone 17 - Baseline ECG feasibility

The audit linked all **6,316** rows of the later NHANES I ECG release to the **6,913**-row tape 4140 by unique survey sequence number. Among the original NHEFS participants with an analyzable 3,650-day outcome, 2,169 development and 2,586 evaluation patients had an ECG row and matching exam date. The evaluation denominator excludes one participant with unknown event/death ordering. This public-use join uses the CDC survey identifier for aggregate statistical analysis. [CDC ECG documentation](https://wwwn.cdc.gov/nchs/data/nhanes1/nh1ecg.pdf) | [Tape 4140 codebook](https://wwwn.cdc.gov/nchs/data/nhanes1/4140.pdf) | [NCHS data use terms](https://www.cdc.gov/nchs/policy/data-user-agreement.html)

| Coverage and 3,650-day outcomes | Development, 1971–73 | Evaluation, 1974–75 |
| --- | ---: | ---: |
| Usable archived ECG / analyzable outcomes | 1,704 / 2,571 (66.3%) | 2,007 / 2,614 (76.8%) |
| No processed ECG row | 402 | 28 |
| Lead count below 12 or unknown after matching | 465 | 579 |
| Qualifying admissions with usable ECG | 51 | 50 |
| Competing deaths with usable ECG | 194 | 135 |
| Right-censored with usable ECG | 12 | 100 |
| Observed event-free at 3,650 days with usable ECG | 1,447 | 1,722 |
| Qualifying admissions without usable ECG | 29 | 22 |

Heart rate, PR and QRS were present for all covered participants. QT was missing for 57 development and 30 evaluation participants. Estimated censoring survival at 3,650 days was 0.992 and 0.946, respectively. The development sample met the 50-admission floor by one event. Coverage differed by exam period, so a paired result would apply to the selected ECG-covered cohort. [Aggregate audit](ecg_augmentation/cohort_audit.json) | [Prespecified rules](ecg_augmentation/analysis_plan.json)

The resting ECGs used a Beckman Digicorder, sequential single channels at 500 samples per second, and 2.5 seconds per lead. The later release gives rates in beats per minute and intervals in milliseconds. Its Novacode features were derived from the archived exam tracings, with known limitations from lead sequencing and signal quality. Both partitions meet the support floors for a retrospective comparison. The exam-day report study requires documentation that the predictor values were available at the index date. No comparison models were fitted, and the study has yet to measure whether ECG improves prediction of 10-year coded HF hospitalization. The ARIC Visit 5 workflow covers a separate 365-day adjudicated ADHF endpoint and still requires the approved bundle. [CDC measurement documentation](https://wwwn.cdc.gov/nchs/data/nhanes1/nh1ecg.pdf#page=2) | [ARIC ECG workflow](../ecg_augmentation/analysis_plan.json)

## Milestone 18 - Independent validation

The first feasibility review identified ARIC Visit 4 as a later independently recruited candidate for the locked 3,650-day coded HF hospitalization endpoint. The evaluation requires approved access and release-specific confirmation of the hospital admission, predictor, mortality and follow-up fields. The recorded alternatives are the original clinical checkpoint and the frozen Milestone 16 probability mapping. [Source review and validation workflow](independent_validation/FINDINGS.md)
