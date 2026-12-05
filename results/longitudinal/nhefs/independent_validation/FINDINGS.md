# Milestone 18 · Independent validation of NHEFS risk

## Candidate and access

ARIC Visit 4 (1996–1998) is the first candidate for evaluating the frozen NHEFS clinical model and its Milestone 16 probability mapping. ARIC recruited its own cohort across four US communities. Its visits are later than the 1971–1975 NHEFS examinations, and ARIC contributed no data to either fitted artifact. The release review must document participant provenance and any known overlap. The public documentation establishes independent recruitment at the study level. Cross-study participant membership has not been verified. BioLINCC requires an approved request and an institutional data agreement. The workspace contained no approved Visit 4 release. [ARIC study and access](https://biolincc.nhlbi.nih.gov/studies/aric/) | [BioLINCC request process](https://biolincc.nhlbi.nih.gov/faq/)

| Requirement | Evidence and remaining check |
| --- | --- |
| Six clinical predictors | The Visit 4 protocol documents seated blood pressure and a 30-second resting radial pulse. Confirm the delivered pressure and pulse fields, whether the pulse is a count or already in bpm, and the mappings for age, recorded sex and current cigarette smoking. Retain protocol differences such as the ARIC random-zero sphygmomanometer. [Blood pressure and pulse protocol](https://aric.cscc.unc.edu/aric9/sites/default/files/public/visitdocuments/v4/Sitting_Blood_Pressure_and_Postural_Changes_in_Blood_Pressure_and_Heart_Rate.4_11.pdf#page=8) |
| Hospital admission endpoint | Use underlying cohort hospital records with admission dates and the first ten ordered discharge diagnoses. A qualifying record has ICD-9-CM 428 or a 428 subcode in one of those positions. The recurrent-event summary groups coding from hospital and death forms and includes a separate adjudication stream, with possible duplicates. Its HF label alone cannot distinguish the target. Verify coverage of the relevant records before and after 2005, when adjudication procedures changed. [ARIC hospital surveillance manual](https://aric.cscc.unc.edu/aric9/sites/default/files/public/surveillancedata/Manual%203%20Version%206.7_0.pdf#page=49) | [Recurrent events dictionary](https://aric.cscc.unc.edu/aric9/sites/default/files/public/surveillancedata/Data%20Dictionary%20Cohort%20%20Recurrent%20Events%20wo%20dates.pdf#page=6) |
| Prior HF, death and censoring | Confirm the documented Visit 4 history and prior admission coverage. Require all-cause death and participant-level hospital follow-up end for the entire baseline roster, including those without any event. ARIC documents censoring at last contact for surveillance outcomes. Death coverage may continue after hospital outcome surveillance ends. [Visit 4 procedures](https://aric.cscc.unc.edu/aric9/sites/default/files/public/visitdocuments/v4/Cohort_Procedures.4_2.pdf#page=22) | [Follow-up dictionary](https://aric.cscc.unc.edu/aric9/sites/default/files/public/surveillancedata/Data%20Dictionary%20Cohort%20%20Recurrent%20Events%20wo%20dates.pdf#page=7) |

MESA Exam 1 (2000–2002) offers a later, independently recruited cohort with follow-up through 2020. Its public documentation identifies HF events, but availability of the admission-level ordered diagnosis fields needed for the locked definition remains unverified. CHS documents ICD-9-coded hospitalizations, with its recruitment age limiting overlap with the model's intended age range to 65–74. Public NHANES mortality follow-up only supports death outcomes. Medicare inpatient claims access is restricted through the CDC Research Data Center and would need a design addressing enrollment and age restrictions. [MESA release](https://biolincc.nhlbi.nih.gov/studies/mesa/) | [CHS files](https://biolincc.nhlbi.nih.gov/media/studies/chs/hidden/intro/Data%20Files.pdf#page=2) | [CHS recruitment](https://biolincc.nhlbi.nih.gov/studies/chs/) | [CDC linked data access](https://www.cdc.gov/nchs/linked-data/about-access/)

## What is ready

The evaluator verifies the original checkpoint, the frozen mapping, and the original development-score bin boundaries against their SHA-256 fingerprints. Both versions use identical patients, follow-up and censoring weights. It computes IPCW AUROC and Brier score, observed Aalen–Johansen incidence, calibration gaps and fixed-model bootstrap intervals. The shared bins use the original model's NHEFS training thresholds. Age groups use 25–64 and 65–74. Recorded-sex and recruitment-center results are reported when the same outcome and follow-up floors are met. Patient bootstraps condition on the observed recruitment centers and fitted models. [Prespecified plan](analysis_plan.json)

The fictional run exercises validation with actual frozen model files and invented patient timelines. The real-data path is blocked pending a release with approved access and reviewed endpoint, predictor and follow-up mappings. Real patient counts and validation metrics are unknown. The ARIC Visit 5 study uses a different, adjudicated 365-day hospitalization outcome. [Fictional run status](fixtures/milestone18/status.json) | [Primary run status](blocked/missing-approved-source/status.json) | [Visit 5 protocol](../../protocol.json)

## Input handoff for an authorized release

Put the normalized files in `data/longitudinal/approved_nhefs_transfer/<bundle>/`. Complete `manifest.json` using the [template](manifest.template.json), documenting release, approved use, cohort provenance, source-to-field mappings, review and exact `patients.csv` checksum. Use approved study identifiers local to the release. The evaluator writes real-run aggregates to the ignored `data/longitudinal/private_nhefs_transfer_runs/<run>/` directory.

Use the column names and order below. Include one row per Visit 4 participant, including those with no observed admission or death. Compute all day offsets on a common axis from Visit 4 day zero. Retain the visit year. If the delivered data provide only Visit 1 offsets, subtract the verified Visit 4 offset for each patient.

```csv
patient_id,site_id,index_year,latest_predictor_day,history,chronology,observed_through_day,first_hf_admission_day,death_day,age_years,female,sbp,dbp,heart_rate,current_smoker
```

| Field | Normalization rule |
| --- | --- |
| `patient_id`, `site_id`, `index_year` | Study participant key, recruitment center and actual Visit 4 year. Confirm uniqueness on the full roster before the event join. |
| `latest_predictor_day` | Latest availability of any supplied predictor, as an integer offset. Preserve a blank for unavailable timing. A value above zero excludes the row. |
| `history`, `chronology` | History is `absent`, `present` or `unknown` based on baseline assessment and prior records. Chronology is `verified` or `indeterminate`. Mark unresolved timing as indeterminate, including a qualifying inpatient record with no usable admission day when it could change the outcome. |
| `observed_through_day` | Last verified day of inpatient admission surveillance, using the release-specific follow-up definition. Derive it from surveillance records for everyone. A date from vital follow-up alone is insufficient. |
| `first_hf_admission_day` | Earliest qualifying admission day relative to index. Include a verified qualifying admission on or before index so the audit can exclude it. Deduplicate raw qualifying admission days per patient. Use a blank for no known qualifying admission. |
| `death_day` | All-cause death day when known. Keep a known death after hospital surveillance ends, which otherwise ends the outcome window as censoring. Use `indeterminate` chronology if a known death lacks a date that could affect the outcome. |
| `age_years`, `female`, `sbp`, `dbp`, `heart_rate`, `current_smoker` | Age in completed years. Recorded female and current smoker use 1 for yes and 0 for no. Pressure is mmHg and pulse is bpm. Use blanks for missing predictor values and leave imputation to the frozen checkpoint. |

```powershell
.\.venv\Scripts\python.exe validate_nhefs_transfer.py --bundle <bundle> --name <run>
```
