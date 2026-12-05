# Local patient-level audit input contract

Place the approved normalized source tables in `data/longitudinal/approved/<bundle>/`. Use pseudonymous source IDs. Keep all restricted files, hashes and row-level outputs under ignored `data/` and follow the source agreement. The CLI writes real-cohort outputs to `data/longitudinal/private_audits/<run>/`.

All files use UTF-8 CSV and the exact ordered headers below. Integer study-day offsets may use a common documented origin or a consistent patient-specific origin shared by all that patient's tables. Index is the end of the baseline Visit 5 day. Explicitly harmonize units and source missing codes before export. Do not use identifiers, timeline/outcome metadata, ECG availability or post-baseline information as predictor features.

| File | Exact columns | Rules |
| --- | --- | --- |
| `patients.csv` | `patient_id,index_day,age_years,hf_history,observation_end_day,death_day` | One completed Visit 5 baseline per patient. History is `no_known_hf`, `known_hf` or `unknown`. Observation end is the last inclusive day of confirmed HF hospitalization surveillance and already capped by administrative cutoff or loss. Blank end means unknown. Blank death day means no documented dated death; a known death without reliable timing needs resolution or explicit upstream exclusion. |
| `events.csv` | `patient_id,event_id,event_day,event_kind` | One row per adjudicated or potentially qualifying hospitalization, deduplicating transfers under the source protocol. Allowed kinds: `definite_adhf`, `probable_adhf`, `indeterminate_adhf`. Preserve known before-index and index-day events. Blank event days are rejected. A header-only table is valid if source review establishes that no qualifying candidate events were present. |
| `measurements.csv` | `patient_id,measurement_id,measurement_day,available_day,feature,value,unit` | Only finite observed measurements. Omit missing measurements and leave unknown availability blank. Allowed feature/units: sbp and dbp (mmHg), bmi (kg/m2), heart_rate (bpm), diabetes and current_smoker (binary 0/1). Age is in patients.csv. Keep only clinically documented baseline values with timing evidence, or let the audit discard older and post-index values. Same-day availability means it was available by end of the baseline day. |
| `ecg.csv` (optional) | `patient_id,record_id,acquisition_day,available_day,waveform_status,lead,sampling_hz,amplitude_unit` | Unique record ID linked to an existing patient. Status is `linked`, `metadata_only` or `unknown`. The audit counts document-reviewed links and timing. A metadata match for MLII/360/mV does not certify the waveform, processing history or classifier compatibility. |
| `manifest.json` | See [template](manifest.template.json) | Fill the exact protocol ID, source release and all reviewed mappings. Use a SHA-256 for every supplied table. Set `mapping_reviewed` true only after the release-specific source review. The template intentionally does not pass approval checks. |

Run the three public or fixture checks and the approved-data audit as follows:

```powershell
.\.venv\Scripts\python.exe audit_longitudinal.py
.\.venv\Scripts\python.exe audit_longitudinal.py --smoke --name my-fixture
.\.venv\Scripts\python.exe probe_longitudinal_demo.py
.\.venv\Scripts\python.exe audit_longitudinal.py --bundle aric-v5 --name first-review
```

The default invocation writes a public blocked status and exits 2 when no approved bundle was supplied. Real bundle failures return a nonzero exit and produce no row-level cohort export. Test runs use unique names. Use PowerShell `Get-FileHash -Algorithm SHA256` for each normalized CSV and lowercase the digest in the manifest.

For `cohort_audit.csv`, the status column distinguishes observed event, event-free horizon, right-censoring, competing death, unresolved chronology and baseline exclusions. `observed_days` is the elapsed time from baseline to that outcome or censor point. The convenience binary field is populated only for observed ADHF or fully observed event-free horizons. Do not drop all blank labels and treat the resulting subset as a population-level risk model. Milestone 14 requires a censoring-aware competing-risk estimator and evaluation design, given sufficient verified source observations.
