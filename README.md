# CardioAI — ECG Intelligence Research Platform

An Explainable Agentic AI Framework with Reinforcement Learning for Personalized Cardiovascular Risk Prediction.

Milestones 1–4 implement offline ECG filtration, validation, beat detection, segmentation and features. Milestone 5 adds a **labeled heartbeat dataset, patient-wise holdout and training-only EDA**. Milestone 6 adds patient-grouped baseline training and held-out evaluation. Milestone 7 integrates the existing engines, saved model and experimental artifacts in a local Streamlit dashboard. This is a research prototype, not a medical diagnostic tool. The models classify individual heartbeat windows; they do not predict future cardiovascular disease risk. Explainable AI, agentic AI and reinforcement learning belong to Semester 2.

## Current status

Semester VIII includes the offline waveform research demo, the adaptive filtering experiments and the longitudinal baseline workflow. Independent heartbeat validation awaits a compatible ECG cohort. Patient-level risk evaluation awaits the reviewed ARIC bundle. See the [external ECG findings](results/external_validation/FINDINGS.md) and the [longitudinal analysis plan](results/longitudinal/risk_baseline/analysis_plan.json).

| Milestone | Completed capability |
| --- | --- |
| 1 | Configurable offline ECG filtration, quality indicators and synthetic validation |
| 2 | Cached MIT-BIH / Noise Stress Test acquisition and real-record filtration benchmarking |
| 3 | R-peak detection, heartbeat segmentation and expert-annotation matching |
| 4 | 21 heartbeat features and descriptive recording-level RR variability |
| 5 | Binary labeled dataset, reproducible patient-wise split and training-only EDA |
| 6 | Baseline classification, patient-grouped CV, held-out evaluation and saved pipelines |
| 7 | Integrated local Streamlit dashboard and compatibility-checked inference |
| 8 | Implemented the external evaluator and audited held-out failures. Independent cohort evaluation remains blocked. |
| 9–11 | Integrated the waveform CNN research demo and evaluated adaptive filtering. |
| 12–13 | Locked the patient-level outcome and implemented the longitudinal source audit. |
| 14 | Implemented and verified the competing-risk clinical baseline on fictional timelines. Approved ARIC evaluation remains pending. |
| 15 | Implemented and verified the paired baseline ECG comparison on fictional measurements. Real evaluation remains pending. |

The primary dataset contains **100,397 labeled heartbeats** from **46 eligible recordings / 45 patients**, with **74,585 N / 25,812 selected abnormal** beats. Training uses **77,227 beats / 36 patients**; testing uses **23,170 beats / 9 patients**, with **zero patient overlap**. Records 201/202 remain grouped as one subject; records 102/104 are excluded because MLII is unavailable.

The selected model is **unweighted Logistic Regression**, chosen using training patient-grouped CV alone:

| Measurement | Verified result |
| --- | ---: |
| Five-fold CV abnormal F1, mean ± SD | 0.5763 ± 0.1340 |
| Held-out accuracy | 0.8040 |
| Held-out abnormal F1 | 0.6381 |
| Held-out sensitivity | 0.5768 |
| Held-out specificity | 0.9012 |
| Held-out AUROC | 0.8691 |
| Held-out average precision | 0.7865 |

These metrics apply to matched, eligible heartbeat windows. Severe patient/subtype failures and lower abnormal-beat retention remain documented below; the dashboard does not establish clinical validity.

Jump to [dashboard launch](#launch-the-research-dashboard), [baseline models](#milestone-6-baseline-models), [project structure](#project-structure-and-outputs), [filtration benchmark](#milestone-2-cached-physionet-benchmark), [R-peak validation](#milestone-3-r-peaks-and-heartbeat-windows), [feature extraction](#milestone-4-feature-extraction-and-recording-variability), or [labeled dataset and EDA](#milestone-5-labeled-dataset-and-eda). See [PROGRESS.md](PROGRESS.md) for actual execution records and [STUDY_GUIDE.md](STUDY_GUIDE.md) for algorithms and formulas.

## Launch the research dashboard

From the project root, using the existing Python 3.14.4 environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://127.0.0.1:8501**. The project configuration binds the server to localhost, disables usage telemetry and provides a restrained scientific theme. Streamlit **1.67.0** was already installed and is now recorded in requirements.txt. No new packages, model training or complete dataset regeneration are needed.

The dashboard reuses existing files in `data/`, `models/` and `results/`. Large dataset CSVs, cached recordings and Joblib model binaries are intentionally ignored by Git, so a fresh checkout needs those local artifacts restored or generated through the documented milestone commands. The app does not download recordings or train models automatically; missing artifacts produce visible messages. CSV signal analysis can be used without a trained model, while classification requires `models/selected_model.joblib` and its matching `model_metadata.json`.

The dashboard is titled **CardioAI — ECG Intelligence Research Platform** and has five workspaces:

- **Project Overview:** implemented acquisition → filtration → R-peak detection → segmentation → features → ML → evaluation architecture, dataset counts and saved CV/test results.
- **ECG Signal Analysis:** cached original MIT-BIH selection or a single ECG column from CSV; full-record filtration, optional notch, engineering quality indicators, peaks, heartbeat windows, unchanged 21 features, Welch PSD and descriptive RR variability.
- **Heartbeat Classification:** the selected saved unweighted Logistic Regression Pipeline, per-beat abnormal-class scores, predictions, feature inspection and detected/segmented/classified/unclassified counts.
- **Experimental Results:** saved synthetic and real filtration, raw/filtered R-peak validation, dataset/patient split, model comparisons, confusion matrices, ROC/PR curves and patient/symbol metrics. No benchmark is rerun when viewing these panels.
- **Research Limitations and Future Scope:** explicit boundaries and proposed adaptive preprocessing, explainable AI, agentic orchestration, personalized future risk prediction and reinforcement learning. These future modules are not implemented.

For cached records, MLII is selected by name at 360 Hz in mV and the existing loader validates header/length/annotations/digital integrity. Missing recordings are not downloaded by the app. Records 102/104 lack MLII and are refused. For CSV, select whether a header is present, how many initial rows to skip, the amplitude column, uniform sampling frequency, lead and amplitude units. Uploads are limited to **20 MiB / 2000000 samples** for interactive use. Missing/nonnumeric/infinite samples are rejected; no rows are silently dropped or interpolated. No automatic lead conversion, resampling, unit conversion or polarity selection occurs.

Classification requires **raw, unfiltered MLII / 360 Hz / calibrated mV**, the existing default **0.5–40 Hz fourth-order zero-phase filter**, notch off, and **200 ms before / 400 ms after** segmentation. The fixed local-RR and QRS-energy settings remain the original feature-engine defaults. CSV acquisition metadata cannot be independently verified: classification requires explicit user confirmation and still carries an external-device validation warning. Incompatible data can be analyzed but cannot be classified. At least two detected peaks and a complete window are required. Notch filtering stays optional because DC power does not rule out environmental interference; enabling it blocks use of this saved classifier.

Press **Analyze ECG** to process the complete recording once. Start/duration controls only slice the completed result and cap display points; they do not refilter a cropped interval. Input changes take effect after pressing Analyze ECG again, and the displayed source identifies the last completed analysis. **Classify heartbeats** applies the original saved pipeline without fitting. The pipeline hash, feature ordering, selected configuration and software versions are checked. Missing model/result files produce visible messages. **Clear session analysis** removes completed analysis and predictions; remove the upload in the uploader to discard its file buffer too.

Uploaded samples, features and predictions remain in session memory and are not written to disk, globally cached or sent to external services. Only public cached MIT-BIH analyses and saved result tables use bounded data caches; the trusted model uses a shared resource cache. Caches include source-file timestamps/sizes for invalidation. Run this local prototype on a trusted machine; multi-user hosting, authentication and clinical data governance are not implemented.

**Interpretation:** scores are abnormal-heartbeat classifier outputs, not calibrated clinical or future cardiovascular risk probabilities. No medical advice, treatment recommendations or diagnosis is provided. Engineering quality flags are not clinical validation. RR variability uses unvalidated detected intervals, not adjudicated NN HRV. Zero-phase filtering and future RR/post-peak features make this offline analysis, not real-time monitoring.

New-record inference scores complete detections without expert annotation gating; paced/unknown/unmatched events cannot automatically be removed. Saved held-out metrics apply only to retrospectively matched eligible windows, not every displayed prediction. On record 106, all **2026** saved eligible predictions/scores matched, but the dashboard scored **2040** complete detections in total. This difference is reported, not treated as improved detection or classification coverage.

Negative findings are read from artifacts: **9/24 SNR degradations per filter order**, **14/24 R-peak F1 degradations**, selected-model patient 212 sensitivity **0.55%**, R-symbol binary recall **4.68%**, and abnormal retention **97.7987%** versus N **99.7259%**. The dashboard does not conceal failures or tune models in response to them.

Verification: all **364 tests passed in 52.72 seconds** (317 prior + 47 new), saved-pipeline prediction parity, live local HTTP/agent interactions, and desktop/mobile browser previews. Run tests with `.\.venv\Scripts\python.exe -m pytest -q`. Missing-input/model/result, notch incompatibility, short/flat recordings, insufficient peaks and session clearing are covered. The local test server is stopped after verification; use the launch command above for a fresh session.

## Milestone 6: baseline models

Use the existing dataset exports; no ECG acquisition or feature regeneration is required:

```powershell
.\.venv\Scripts\python.exe train_models.py --smoke
.\.venv\Scripts\python.exe train_models.py
.\.venv\Scripts\python.exe -m pytest -q
```

The smoke uses at most 80 rows per **training** patient, three grouped folds and five trees; its resubstitution scores are plumbing checks, not held-out estimates. Its files stay under `results/ml/smoke/` and `models/smoke/`. The full experiment uses the unchanged 77227/23170 split with 36/9 disjoint patients, the explicit ordered **21-feature allowlist**, seed 42 and five-fold StratifiedGroupKFold. Every fold has disjoint patients and both binary classes. Split hashes, identities, schema, labels, missing values and duplicate keys are checked. Invalid exports fail rather than being silently deduplicated or reassigned.

Every configuration uses a Pipeline containing schema validation and **training-fitted median imputation**. Logistic Regression also uses training-fitted StandardScaler; Random Forest does not. Entirely missing fitting-partition features remain in the schema with an explicit zero fallback, reported in the audits. No such column occurred in this experiment. The 141 training and 34 test missing cells remain unchanged in the source exports. Neither validation nor test values fit preprocessing; class-balanced weights are also calculated within each fitting partition.

Fixed Logistic Regression settings are C=1, lbfgs, max_iter=3000; fixed forests use 100 trees, max_depth=16, min_samples_leaf=2, sqrt feature sampling and four tree jobs. Each is run unweighted and with `class_weight="balanced"`; a majority DummyClassifier provides context. No hyperparameter search, SMOTE, feature selection, calibration or threshold tuning is performed. The preferred candidate is selected by **mean training-CV abnormal F1**, with mean balanced accuracy then AP as tie-breakers. The decision is written before held-out predictions. Test scores never change the selection.

Actual five-fold CV means (F1 also shows sample standard deviation, not a confidence interval):

| Configuration | Abnormal F1 mean ± SD | Balanced accuracy | Average precision |
| --- | ---: | ---: | ---: |
| **Logistic unweighted: selected** | **0.576256 ± 0.134002** | **0.725489** | **0.665760** |
| Logistic balanced | 0.535178 ± 0.070408 | 0.707401 | 0.647388 |
| Forest unweighted | 0.484170 ± 0.124412 | 0.665205 | 0.514425 |
| Forest balanced | 0.482574 ± 0.122423 | 0.667884 | 0.528618 |
| Majority dummy | 0.000000 ± 0.000000 | 0.500000 | 0.244974 |

Held-out results on **23170 eligible matched windows from 9 patients**, positive=abnormal:

| Configuration | Accuracy | Balanced accuracy | Precision | Sensitivity | Specificity | F1 | AUROC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic unweighted: selected** | **0.804014** | **0.739000** | **0.714107** | **0.576779** | **0.901220** | **0.638138** | **0.869082** | **0.786450** |
| Logistic balanced | 0.757488 | 0.740158 | 0.579193 | 0.696917 | 0.783399 | 0.632625 | 0.860918 | 0.787203 |
| Forest unweighted | 0.742857 | 0.660391 | 0.592342 | 0.454624 | 0.866157 | 0.514425 | 0.811992 | 0.697702 |
| Forest balanced | 0.754812 | 0.698723 | 0.597045 | 0.558773 | 0.838674 | 0.577275 | 0.841466 | 0.725302 |
| Majority dummy | 0.700388 | 0.500000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.500000 | 0.299612 |

The selected model has macro F1 **0.751877** and confusion matrix `[[14625,1603],[2938,4004]]` (true rows/predicted columns: N, abnormal). Balanced LR increases sensitivity while reducing precision/specificity; weighting does not guarantee better F1. Model preference remains the CV decision even where another configuration has a better secondary held-out metric.

Important negative results: selected-model sensitivity for patient 212 is **10/1825 = 0.005479**; right bundle-branch-block `R` binary recall is **104/2222 = 0.046805**. J has **0/50**, S **0/2**, a **0/2** and j **0/1** correctly classified abnormal beats. Ventricular V recall is **2732/2867 = 0.952912**. These are binary target recalls conditional on an expert symbol, not subtype predictions. Patient 232 has no N examples, so its specificity, balanced accuracy, AUROC and AP are explicitly missing. Single-patient and rare-symbol numbers are descriptive, not independent population estimates.

Outputs under `results/ml/`:

- Required `model_comparison.csv`, `cross_validation_results.csv`, `test_predictions.csv`, `per_patient_metrics.csv`, `per_annotation_metrics.csv`, `evaluation_summary.json`, `feature_importance.csv`.
- `cross_validation_summary.csv`, `cv_folds.json`, `selection.json`, `logistic_coefficients.csv`, `verification.json` and separate copied detection class/symbol coverage.
- Seven PNGs: confusion matrices, ROC/PR curves, held-out comparison, grouped-CV comparison, RF importance, LR coefficients and per-patient F1.

Five fitted pipelines and a separate **`models/selected_model.joblib`** are saved, with `model_metadata.json` recording configuration, feature ordering, versions, split/model hashes and results. Reloaded predictions match exactly; probabilities agree within absolute `1e-14` for parallel tree summation. Model binaries and large row-level prediction CSVs are ignored by Git. The full run took **60.682 seconds**; final selected-model fit/inference took **0.345/0.016 seconds** (inference includes both predict and predict_proba, excludes ECG processing). These are single-run times.

All **317 tests passed in 12.66 seconds**. Independent verification checked all 23170 prediction rows, six persisted pipelines, train-only imputation/scaling statistics, five global metric rows, 45 patient rows, 45 symbol rows, fold assignments and seven plots. No working signal-processing module or source dataset was regenerated or modified.

Metrics describe only **matched, eligible, complete heartbeat windows**, not all beats in a recording. Detection coverage remains separate: the source cohort retained 99.7259% of N versus 97.7987% of selected abnormal annotations. Detector selection bias, arrhythmia enrichment, correlated beats, only nine held-out patients, severe patient/subtype failures and offline future-dependent features prevent clinical/general population conclusions. Feature importance and coefficients do not establish causality or clinical significance. Milestone 7 integrates these saved experiments into the dashboard; prospective risk prediction, SHAP, agentic AI and reinforcement learning remain unimplemented.

## Run in the existing environment

Use Python **3.14.4**. The existing `.venv` already contains the dependencies; `requirements.txt` records the versions tested here. From the project directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe demo_filter.py
```

`pytest.ini` keeps temporary test files in the ignored workspace directory `.pytest_tmp` because the system pytest temp directory was inaccessible in this session. This directory is test scratch space and pytest may clear it.

The default demonstration creates 30 seconds at 250 Hz using NeuroKit2 ECGSYN, no built-in noise and seed 42. It adds a 0.5-unit, 0.2 Hz baseline sinusoid, 0.3-unit DC offset and a 0.15-unit, 80 Hz noise sinusoid. Synthetic amplitudes are arbitrary units, not calibrated millivolts. Contamination is deterministic; the seed controls ECG synthesis. Outputs are overwritten when reusing an output directory.

```powershell
# Environmental mains contamination and optional notch
.\.venv\Scripts\python.exe demo_filter.py --mains-amplitude 0.2 --notch 50 --output-dir results/mains_demo
# Change contamination and acquisition frequency
.\.venv\Scripts\python.exe demo_filter.py --fs 360 --baseline-amplitude 0.3 --dc-offset 0.1 --high-frequency-amplitude 0.2
# One ECG column from a CSV with a header; column indices start at zero
.\.venv\Scripts\python.exe demo_filter.py --csv data/ecg.csv --column 1 --skip-header 1 --fs 250 --output-dir results/csv_demo
# ADC saturation can only be checked with known limits in the same amplitude units
.\.venv\Scripts\python.exe demo_filter.py --csv data/ecg.csv --fs 250 --adc-min 0 --adc-max 4095 --output-dir results/adc_demo
```

`--help` lists all options. Supply the actual uniform sampling frequency; CSV timestamps are not interpreted, irregular samples are not resampled, and missing samples are rejected. Select the ECG column explicitly if the first CSV column contains timestamps. CSV runs have no known clean reference, so SNR/RMSE/correlation are unavailable. Do not supply synthetic-data ADC limits unless meaningful for those arbitrary units.

## Engine usage

```python
from src import ECGFilterEngine, load_ecg_csv

engine = ECGFilterEngine(sampling_frequency=250, notch_frequency=None)
raw = load_ecg_csv("data/ecg.csv", column=0, skip_header=0)
result = engine.filter(raw)
filtered = result.filtered
print(result.processing_seconds)
frequencies, psd = engine.power_spectral_density(filtered)
```

The engine uses separate fourth-order Butterworth high-pass (0.5 Hz) and low-pass (40 Hz) designs, combined as SOS and processed forward and backward. Optional 50/60 Hz notch defaults to disabled with quality factor 30. Parameters must satisfy `0 < highpass < lowpass < fs/2`; an active notch must also be below Nyquist. Real finite 1-D arrays are copied; input values are preserved, including read-only arrays. Invalid dimensions, short recordings, NaN and infinity are rejected. Default padding requires at least 28 samples (34 with notch), but this numerical minimum does **not** ensure meaningful low-frequency estimation. Prefer recordings spanning several cycles of the high-pass cutoff.

The **0.5–40 Hz default passband targets rhythm analysis**. It can alter ECG morphology, ST segments and other low-frequency information and does not establish diagnostic fidelity. Forward-backward filtering needs future samples and a full recording: it is **not continuous real-time filtering**. Boundary transients remain. A hardware acquisition chain still needs appropriate analog anti-aliasing.

The sensor uses DC power, so a mains notch is not automatically needed. Environmental coupling through electrodes, cables and nearby devices remains possible. Inspect the PSD and enable a notch when justified. The low-pass already attenuates 50/60 Hz, and an extra notch can unnecessarily change the waveform. Sensor, microcontroller, ADC limits and units remain unconfirmed.

## Project structure and outputs

| Files or directory | Purpose |
| --- | --- |
| `app.py`, `.streamlit/config.toml` | Dashboard entry point, localhost settings and scientific theme |
| `src/preprocessing.py`, `src/signal_quality.py`, `src/visualization.py` | Filtering, validation, CSV loading, quality indicators, PSD and saved graphs |
| `src/dataset_loader.py`, `src/evaluation.py` | Paired MIT-BIH/NST acquisition and filtration evaluation |
| `src/rpeak_detection.py`, `src/segmentation.py` | NeuroKit peak detection, RR summaries, expert matching and aligned heartbeat windows |
| `src/feature_extraction.py`, `src/hrv.py` | Unchanged 21-feature engine and RR / caller-validated NN statistics |
| `src/dataset_builder.py`, `src/label_mapping.py`, `src/data_split.py` | Original-record dataset preparation, binary label policy and verified patient grouping |
| `src/model_training.py`, `src/model_evaluation.py` | Leakage-safe pipelines, grouped CV, persistence and classification metrics |
| `src/inference.py` | Local input orchestration, model compatibility checks and saved-pipeline prediction |
| `demo_filter.py`, `benchmark_filters.py`, `benchmark_rpeaks.py`, `demo_features.py` | Reproducible signal-processing demonstrations and validation |
| `build_dataset.py`, `explore_dataset.py`, `train_models.py` | Dataset preparation, training-only EDA and baseline experiments |
| `tests/` | Automated numerical, validation, leakage, persistence, inference and dashboard smoke tests |
| `data/` | Ignored local WFDB recordings, intermediate caches and scratch verification files |
| `models/` | Fitted pipelines, selected model, model metadata and usage documentation |
| `results/benchmark/`, `results/rpeaks/`, `results/features/` | Saved filtration, detection and feature experiments |
| `results/dataset/`, `results/ml/`, `results/dashboard/` | Dataset/EDA exports, ML evaluation and dashboard verification |
| `requirements.txt` | Dependency versions verified in the existing environment |
| `STUDY_GUIDE.md`, `PROGRESS.md` | Mathematical foundations, interpretation, actual results and remaining scope |

The synthetic filtration demonstration also saves:

- `results/ecg_comparison.png`, `results/psd_comparison.png`: saved comparison graphs.
- `results/ecg_signals.csv`: time, raw, filtered and (synthetic runs only) clean reference.
- `results/metrics.json`: parameters, versions, filter-only timing, quality flags and actual measurements.

The elapsed time includes validation/copying and filtration, excluding synthesis, metrics, I/O and plotting. Full-recording reference metrics are always reported for synthetic runs. Separately labelled interior metrics exclude three seconds at each edge when enough samples exist. Clean-reference filtration is also measured to expose inherent distortion. Undefined or infinite metrics are JSON `null`; quality flags are engineering heuristics with potential false positives, not clinically validated scores.

Milestones 2–5 add real-record validation, detection, segmentation, features and patient-separated dataset preparation below. Milestone 6 adds baseline models, and Milestone 7 integrates the local dashboard described above.

## Milestone 2: cached PhysioNet benchmark

```powershell
# Acquire and validate the 14 records (42 header/waveform/annotation files)
.\.venv\Scripts\python.exe benchmark_filters.py --download-only
# Reproduce the primary benchmark entirely from the cache
.\.venv\Scripts\python.exe benchmark_filters.py --offline
# Also run a separate controlled mains experiment, with and without a notch
.\.venv\Scripts\python.exe benchmark_filters.py --offline --mains-experiment
.\.venv\Scripts\python.exe -m pytest -q
```

WFDB 5.10.0 is included in `requirements.txt`. First-time acquisition requires network access. If a network or permission restriction prevents download, run the first command locally with internet access, then rerun using `--offline`. Cached runs make no network requests. The initial restricted-network attempt in this development session failed; a permitted network run downloaded the requested files successfully.

`src/dataset_loader.py` obtains MIT-BIH Arrhythmia references **118 and 119** and their twelve Noise Stress Test variants at **−6, 0, 6, 12, 18 and 24 dB**. Cache directories are `data/mitdb/1.0.0/` and `data/nstdb/1.0.0/`. This paired benchmark downloader acquires only those required records, not the pure `bw`, `ma`, `em` noise recordings. Milestone 5 subsequently cached all **48 original MIT-BIH records** in the same MIT-BIH directory. Database version, decoded checksums, initial samples, both named leads (**MLII**, **V1**), **360 Hz**, **mV** units and **650000 samples** are checked for the paired benchmark. `metadata.json` includes SHA-256 hashes of every cached benchmark file. Nonempty corrupted cache files fail verification; remove the identified damaged file and rerun `--download-only` to repair it.

`src/evaluation.py` reuses `ECGFilterEngine` through a small SOS-design adapter for single-pass high/low-pass orders **2, 4 and 6**. The existing fourth-order engine is unchanged. All comparisons use the same 0.5–40 Hz cutoffs, full recordings, channels, intervals and original reference target. Notch is disabled in the primary benchmark. `--mains-experiment` adds a known **0.1 mV peak 50 Hz sinusoid**, then compares order 4 with no notch versus a 50 Hz notch (Q=30). Use `--mains-frequency 60` or `--mains-amplitude` to change this separate experiment. This tests a controlled interference condition and does not assert intrinsic mains contamination in NST recordings. DC power does not rule out environmental mains coupling.

The documentation specifies five initial noise-free minutes, then alternating two-minute noisy and noise-free intervals. The final incomplete interval is retained. The **entire recording is filtered before intervals are selected**; transition and boundary samples remain in the metrics. Each row reports interval type, sample bounds, sample count, input/output SNR, improvement, RMSE, Pearson correlation and full-record processing time. Pooled rows recompute metrics from all samples of one interval type. Repeated full-record timings must not be summed across interval rows.

NST physical samples have an initial constant offset relative to the reference (observed here: **−5.12 mV**). The loader verifies and removes that offset once using the first noise-free five minutes. It applies no temporal shift, resampling or gain fit. Later noise-switching offsets remain. Absolute metrics retain reference baseline and later offsets; separately labelled `centered_` metrics remove each compared segment's mean. Neither metric reproduces PhysioNet's nominal QRS/noise SNR calibration. Clean-reference filtering is evaluated independently to reveal filter distortion.

Record 118 annotation positions match exactly. For each record 119 variant, **35 annotation positions differ by up to 31 samples** from current MIT-BIH annotations, while counts and symbols match. The loader records these differences and establishes sample alignment from the initial and later noise-free waveforms; it never shifts the waveform to match edited annotations. PhysioNet reports historical corrections to the 119 annotations.

Outputs in `results/benchmark/`:

- `measurements.csv` / `.json`: interval and pooled metrics for every pair/channel/order.
- `reference_distortion.csv` / `.json`: clean-reference controls, saved once per reference/channel/order.
- `mains_experiment.csv` / `.json`: separate controlled mains results, when requested.
- `metadata.json`: configuration, methodology, alignment diagnostics, versions and file hashes.
- `summary.json`: descriptive ranges across pooled noisy cases; `verification.json`: independent checks performed on the saved artifacts in this session.
- `snr_improvement.png`, `rmse.png`, `filter_order_comparison.png`: per-record/channel order comparisons.
- `examples/<record>_<lead>/ecg_comparison.png` and `psd_comparison.png`: order-4 noisy-window examples for all 24 pair/channel combinations. Waveforms show 330–340 seconds with relative plot time; PSD covers 300–420 seconds.

JSON uses `null` and CSV uses blank cells for undefined/infinite numbers, including the infinite input SNR of exact clean-reference controls. Reusing an output directory overwrites generated files; consult `metadata.json` for the current run configuration, especially before interpreting optional mains files left by a previous run. Actual measurements and negative findings are recorded in `PROGRESS.md`.

These NST variants primarily evaluate **electrode motion** and derive from **only two reference recordings**. Channels, noise levels and intervals are repeated observations, not independent patients. Results are not general clinical validation, abnormality classification or cardiovascular risk prediction. Keep all variants of a reference/patient together in any future data split.

### Observed results (2026-11-30)

**88 automated tests passed**. The executed benchmark saved 1224 measurement rows, 204 reference-distortion rows, 816 separate mains-experiment rows and 51 PNGs. Across the 24 pooled noisy record/channel/SNR cases per order:

| Order per stage | Absolute SNR improvement range (dB) | Cases with worse SNR |
| --- | ---: | ---: |
| 2 | −16.638 to +12.570 | 9/24 |
| 4 | −16.577 to +12.385 | 9/24 |
| 6 | −16.533 to +12.374 | 9/24 |

For order 4, all four nominal 18 dB and all four nominal 24 dB cases worsened. Clean-reference order-4 RMSE across the four record/lead combinations was **0.547–0.877 mV**, with correlation **0.788–0.957**, showing that baseline removal and morphology changes remain significant relative to the original reference. The separately mean-centered noisy SNR improvement still ranged from **−11.348 to +9.992 dB**. No order is declared universally best.

The controlled 50 Hz experiment improved output SNR with a notch by **0.000233–0.028301 dB** versus order 4 without a notch, a small benefit under these specific conditions. Initial learning-interval input errors are near floating-point roundoff after offset calibration; resulting extremely large input SNRs and negative improvements there should not be interpreted as physical 300 dB performance. Evaluate their RMSE and clean-reference distortion instead. See `PROGRESS.md` for exact validation checks and timing.

Dataset sources: [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), [Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/), [NST generation and SNR definitions](https://physionet.org/physiotools/wag/nst-1.htm), [annotation update history](https://archive.physionet.org/cd-updates/). Cite the datasets and comply with their attribution licenses when sharing derived work.

## Milestone 3: R peaks and heartbeat windows

```powershell
# Uses only the existing dataset cache; never downloads implicitly
.\.venv\Scripts\python.exe benchmark_rpeaks.py
.\.venv\Scripts\python.exe -m pytest -q
# Optional explicit settings; use a separate output directory for comparisons
.\.venv\Scripts\python.exe benchmark_rpeaks.py --tolerance-ms 150 --pre-ms 200 --post-ms 400 --output-dir results/rpeaks_custom
```

If the cache is missing, use the Milestone 2 download command first. No additional dependencies are required. The new modules reuse the existing engine, loader, validation and NST interval utilities; working Milestone 1/2 source files are unchanged.

```python
from src.rpeak_detection import detect_rpeaks
from src.segmentation import segment_heartbeats

# Raw input: request exactly one pass through the existing 0.5–40 Hz engine
result = detect_rpeaks(raw_ecg, sampling_frequency=360, filter_raw=True)
# For an array already filtered elsewhere, instead use:
# result = detect_rpeaks(filtered_ecg, 360, input_kind="filtered")
segments = segment_heartbeats(result.processed_signal, result.rpeaks, 360)
print(result.average_heart_rate_bpm)
print(segments.heartbeats.shape, segments.skipped_boundary_count)
```

`detect_rpeaks` calls NeuroKit2's documented `ecg_peaks(method="neurokit", correct_artifacts=False)` directly. By default `filter_raw=False`, so raw data is detected as supplied; neither `ecg_clean` nor `ecg_process` is called. `filter_raw=True` explicitly requests the existing filter for raw input. Combining it with `input_kind="filtered"` raises an error to prevent double preprocessing. The filtered benchmark branch runs the existing engine once externally, then passes the result straight to detection. Internal gradient smoothing belongs to the detection algorithm and is not another ECG-cleaning pass. The raw benchmark is an intentionally uncleaned baseline; NeuroKit's method is normally intended for cleaned ECG.

Results contain sorted unique zero-based `rpeaks`, RR intervals in seconds/milliseconds, `average_heart_rate_bpm = 60 / mean(RR seconds)`, the signal actually used, processing time and status. No peaks or one peak gives empty RR arrays and `None` heart rate. Constant signals return no peaks; signals shorter than the detector's 750 ms averaging window return `insufficient_samples`. Empty/non-finite/non-1-D ECG raises `ValueError`. Sampling frequency must be finite, positive and sufficient for a nonzero 100 ms smoothing window; optional filtering additionally requires valid engine cutoffs.

Segmentation defaults to **200 ms before / 400 ms after** each peak. Each duration is rounded to the nearest sample, half upward. At 360 Hz the window has 72 pre-samples and 144 post-samples: **216 samples**, using `[peak-72, peak+144)`. The peak is at column 72. Incomplete boundary windows are skipped and counted; no padding or stretching is used. Returned start/stop samples and retained peak indices refer to the original recording. Windows may overlap and are fixed-duration excerpts, not guaranteed complete cardiac cycles.

### Validation and outputs

The benchmark evaluates both references, both MLII/V1 leads and all six NST noise levels, raw versus once-filtered (**56 runs**). It uses current MIT-BIH expert `atr` beat positions consistently for reference and NST records, recording the known older NST-119 annotation differences. The accepted standard beat symbols are `N L R B A a J S V r F e j n E / f Q ?`; rhythm changes, artifact markers, flutter markers, waveform labels and noncaptured pacing spikes are excluded. This includes ectopic, paced and unclassifiable beats; it is not normal-beat-only evaluation. Actual selection: **2278 beats** for 118 and **1987 beats** for 119, excluding 23 and 107 non-beat events respectively.

One-to-one chronological matching uses an inclusive **150 ms** tolerance by default (54 samples at 360 Hz). It maximizes matched-event count using earliest feasible pairs; it does not minimize timing error. The program reports TP, FP, FN, precision, recall, F1, signed/absolute timing errors, detection/filter time, RR/rate and segmentation counts. Full-record matching precedes NST interval stratification: matched TP/FN follow the expert sample, unmatched FP follows the detection sample. This preserves matches across interval boundaries. Rates and RR are calculated from consecutive full-record detections, never by concatenating separated noisy intervals.

Outputs in `results/rpeaks/`:

- `metrics.csv` / `.json`: **872** full, interval and pooled performance rows.
- `noise_summary.csv` / `.json` and `summary.json`: pooled counts across both references/leads, plus all 24 paired F1 changes.
- `detections.json`: all peak indices, retained segmentation centers, statuses and per-run summaries.
- `rr_intervals.csv`: every consecutive detected RR interval, with original sample locations.
- `metadata.json`: fixed settings, annotation selection/alignment audits, dependency versions and cache hashes.
- `precision_comparison.png`, `recall_comparison.png`, `f1_score_comparison.png`, `reference_performance.png`.
- `examples/<record>_<lead>/`: detected/expert ECG overlays, RR plots and individual heartbeat plots (**88 PNGs total**). Display windows are fixed at 30–40 s for references and 330–340 s for NST; heartbeat figures show the first three complete detections independently per branch, which for NST lie in the initial learning period.
- `verification.json`: independent saved-artifact checks performed in this session.

### Actual detection findings

**141 tests passed in 9.51 seconds**, including all existing tests and the new detection/segmentation checks.

Pooled noisy-interval F1, calculated by summing TP/FP/FN across the two references and both leads:

| Nominal NST SNR (dB) | Raw F1 | Filtered F1 |
| ---: | ---: | ---: |
| −6 | 0.434662 | 0.511202 |
| 0 | 0.723929 | 0.735173 |
| 6 | 0.892435 | 0.874596 |
| 12 | 0.958366 | 0.951197 |
| 18 | 0.988809 | 0.986316 |
| 24 | 0.997581 | 0.996510 |

Filtering improved F1 in **9/24** individual noisy cases, tied in **1/24** and worsened it in **14/24**. Original-reference F1 ranged from **0.998244–1.000000 raw** and **0.998684–1.000000 filtered**; even a perfect F1 within 150 ms does not imply exact R-peak localization. Fixed detector settings, tolerance and windows were declared before running; no parameters were tuned on these recordings. This is a descriptive development benchmark using **two underlying ECGs**, not independent clinical validation. Preserve patient/reference grouping for future splits. Milestone 4 adds feature extraction below; Milestones 6 and 7 provide the separate baseline-classification experiment and integrated dashboard.

The NeuroKit method uses gradient thresholding and positive local maxima; inverted/biphasic QRS, fast rhythms, ectopic beats and electrode motion can cause errors. Detected RR/rates and windows include such mistakes; they are not clinical measurements or beat-type labels. See [NeuroKit ECG documentation](https://neuropsychology.github.io/NeuroKit/functions/ecg.html#ecg-peaks), [NeuroKit method source](https://neuropsychology.github.io/NeuroKit/_modules/neurokit2/ecg/ecg_findpeaks.html), [PhysioNet beat annotation criteria](https://physionet.org/static/lightwave/doc/annotations.html), and `STUDY_GUIDE.md` for details.

## Milestone 4: feature extraction and recording variability

```powershell
.\.venv\Scripts\python.exe demo_features.py
.\.venv\Scripts\python.exe -m pytest -q
# Optional settings; keep runs with different settings in separate directories
.\.venv\Scripts\python.exe demo_features.py --channel V1 --intervals-before 5 --intervals-after 5 --output-dir results/features_v1
```

The default demo uses **only cached references 118/119, MLII**, without downloading or reading noisy variants. It runs raw ECG → existing default filter once → existing NeuroKit detector without further cleaning → existing 200/400 ms segmenter → feature extraction. Pandas **3.1.1** was already installed and is now recorded as a direct dependency. No working filtration, detection, segmentation, dataset or evaluation module was changed.

```python
from src.feature_extraction import FEATURE_COLUMNS, METADATA_COLUMNS, extract_heartbeat_features
from src.hrv import hrv_from_rpeaks

# filtered, peaks and segments come from the existing pipeline at the same fs
frame = extract_heartbeat_features(
    filtered, fs, peaks, segments, recording_id="118",
    signal_channel="MLII", amplitude_unit="mV",
    intervals_before=5, intervals_after=5, minimum_local_intervals=2,
)
candidate_features = frame[list(FEATURE_COLUMNS)]
provenance = frame[list(METADATA_COLUMNS)]
variability = hrv_from_rpeaks(peaks, fs, recording_duration_seconds=len(filtered) / fs)
```

The pipeline accepts the existing `HeartbeatSegments` object or a plain 2-D array containing all complete windows in peak order. For plain arrays, `pre_ms`/`post_ms` describe their geometry. It verifies that segment samples equal their original ECG slices and that peak/time grids agree. Sorted unique full-record peaks are required, including peaks whose boundary windows were skipped. This preserves neighbouring RR context. NaN/infinite ECG samples, malformed segments and misalignment are rejected; undefined **features** remain NaN instead of being imputed.

Each valid complete heartbeat gets **21 candidate features**:

- **7 temporal:** previous RR, next RR, previous/next ratio, local mean RR, local sample SD, previous-RR deviation from local mean and local heart rate.
- **14 morphology/statistics:** detected-R amplitude, max, min, peak-to-peak amplitude, mean, median, population SD, population variance, discrete energy, RMS, population skewness, excess kurtosis, fixed-region energy and its ratio to total energy.

Default local context includes up to five previous and five next intervals, clipped at recording boundaries. Mean/rate require at least two local intervals by default; sample SD always requires at least two. Missing neighbours remain missing. Next RR, its ratio and future local context require future beats, so these are **offline features**. The default QRS-energy region is **[R−50 ms, R+50 ms)**, 36 samples at 360 Hz, not clinical QRS duration. An incomplete region gives missing region features. Energy is `sum(x²)` in amplitude-unit² and depends on sampling rate/window length; `energy/fs` would approximate an amplitude-squared time integral. No voltage normalization or baseline subtraction is introduced.

`METADATA_COLUMNS` contains recording/channel identifiers, original peak/time, sampling frequency, amplitude unit, segment bounds and context/QRS availability. `FEATURE_COLUMNS` contains only the 21 numeric candidates. DataFrame attributes and the saved schema record this separation. No annotation labels are loaded or introduced as features. CSV exports do not retain DataFrame attributes, so use `feature_schema.json` when loading saved data.

### RR variability versus NN HRV

`src/hrv.py` calculates recording-level mean interval, average heart rate, interval SD, RMSSD and percentage of eligible successive differences over 50 ms. Without validated normal intervals, results are labelled **`RR_unvalidated`**, use **SDRR/pRR50**, and leave **SDNN/pNN50 missing**. Detected RR intervals in these arrhythmic reference ECGs must not silently become normal-to-normal intervals.

`calculate_hrv(rr_ms, valid_mask=..., validated_nn_mask=...)` supports caller-validated NN intervals. Both masks must align with the **original interval sequence**. An NN interval requires both endpoint beats to be validated normal, as well as acceptable signal quality; reject both touching intervals around an abnormal beat. Do not first delete abnormal peaks and construct new intervals. NaN/rejected intervals remain gaps. Successive differences use only originally adjacent accepted intervals, never compressed accepted arrays. The pRR50/pNN50 denominator here is the number of eligible adjacent differences; compare this convention before comparing other implementations. A `1e-9 ms` numerical tolerance prevents exact 50 ms sample-grid differences from being counted due to floating-point roundoff.

The configurable **300-second** minimum is a reporting flag, reflecting a conventional five-minute short-term recording length, not proof of HRV validity. The function also reports accepted duration and longest contiguous accepted duration. Mathematically computable short-record values remain available but flagged; mean needs one interval, sample SD two, and RMSSD/p50 at least one original adjacent pair. No artifact correction/interpolation is performed. Duration, stationary conditions, valid NN identification and acquisition quality all matter. These full-record outputs are not five-minute standardized clinical measurements, and no HRV conclusion is calculated from one heartbeat window.

### Actual outputs and results

**209 tests passed in 9.95 seconds**, including all prior tests. The default demo produced **4265 rows × 31 columns**: 2278 rows for 118 and 1987 for 119; 10 columns are metadata and 21 are features. It preserved **10 missing temporal cells** (five per recording), with no boundary segments skipped and no incomplete QRS-energy regions.

| Reference (MLII) | Mean RR (ms) | Rate (bpm) | SDRR (ms) | RR RMSSD (ms) | pRR50 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 118 | 792.188796 | 75.739521 | 93.084706 | 113.484330 | 15.158172 |
| 119 | 908.413058 | 66.049249 | 256.572356 | 463.577719 | 64.584383 |

These are uncorrected RR variability descriptions, including ectopy/detection errors, not clinical NN HRV or risk conclusions. SDNN/pNN50 remain blank. Both recordings last approximately 1805.556 seconds; meeting the duration flag does not resolve interval quality or normality.

Outputs in `results/features/`:

- `heartbeat_features.csv`: all 4265 aligned rows; undefined measurements are blank.
- `recording_variability.csv` / `.json`: two recording-level RR summaries (JSON null for undefined values).
- `feature_definitions.csv`, `feature_schema.json`, `variability_definitions.csv`: definitions, units and explicit column roles.
- `processing_times.csv`, `metadata.json`: stage times, settings, missingness audits, versions and six reference-file hashes.
- Three feature-distribution PNGs, `rr_histograms.png`, `feature_correlations.png` and two annotated heartbeat PNGs: **7 plots** total.
- `feature_correlations.csv`, `correlation_pair_counts.csv`: only the 21 feature columns, with pairwise missing-value handling and observation counts.
- `verification.json`: independent numerical/artifact checks performed in this session.

Total load-through-variability processing was **0.364 s** for 118 and **0.350 s** for 119 in the final run, excluding plots/output writing. Timings vary and do not establish continuous real-time performance. All 21 features for all rows, recording summaries, missingness, correlation cells, source hashes and plots were checked. Correlations/distributions describe repeated beats from two ECGs and can reflect mathematical coupling and recording differences; they are not independent-subject evidence. No noisy variants are combined as independent training examples. This feature demonstration does not train models; Milestone 6 above supplies the separate classification experiment.

## Milestone 5: labeled dataset and EDA

```powershell
# Small cached-record generation check (118/119); deliberately no holdout here
.\.venv\Scripts\python.exe build_dataset.py --smoke --offline
# Acquire missing original records with WFDB, reusing the existing cache
.\.venv\Scripts\python.exe build_dataset.py --download-only
# Full build, followed by feature EDA from training patients only
.\.venv\Scripts\python.exe build_dataset.py --offline
.\.venv\Scripts\python.exe explore_dataset.py
.\.venv\Scripts\python.exe -m pytest -q
```

`build_dataset.py` without `--offline` can acquire missing files automatically. If network access fails, run the download-only command locally with internet access, then rerun offline. `--no-cache` recomputes derived tables. All 48 original MIT-BIH file sets are now cached under `data/mitdb/1.0.0/`; existing 118/119 files were reused. No NST recording is accepted for the primary dataset. Compressed per-record derived tables live under ignored `data/dataset_cache/`, keyed by source hashes, processing-code hashes, dependency versions and matching tolerance.

The existing filter, detector, segmenter and 21-feature engine are unchanged. The new acquisition adapter extends the earlier two-record loader's scope to the full original release. It validates record IDs, header length/fs, MLII presence, mV units, digital checksum/initial sample and expert annotation availability. Selection is by **channel name**, not channel number: record 114 correctly uses channel index 1. Records **102 and 104** lack MLII and are explicitly excluded; V5/V1 data is never silently substituted.

### Binary labels and metadata

| Role | Annotation symbols |
| --- | --- |
| Class 0 | `N` only |
| Class 1 | `L R B A a J S V r F e j n E` |
| Excluded beats | `/ f` (paced/paced fusion), `Q ?` (unknown/unclassified) |
| Excluded non-beats | empty code, `[ ! ] x ( ) p t u`, backtick, apostrophe, `^ | ~ + s T * D =`, double quote, `@` |

Every unrecognized code is also excluded. The exact machine-readable lists are in `label_mapping.json`. This is a custom **N-versus-selected-abnormal heartbeat** mapping, not an AAMI class grouping. `F` (ventricular/normal fusion) is included; `f` (paced fusion) is excluded. Case matters: `N` and `n` have different meanings. An N beat does not imply a healthy patient or a normal rhythm, and non-beat flutter markers are not supervised heartbeat examples.

All standard beat annotations compete in the existing full-record one-to-one 150 ms matching method **before** paced/unknown exclusions. A complete detected window is retained only if its matched expert symbol belongs to the binary mapping. Unmatched detections are excluded from supervision and counted. Matching is chronological earliest-feasible, maximizing count rather than minimizing timing error; ambiguous close events can still be misassigned. Both detection and retained-window coverage are reported by class/symbol to expose selection bias.

Each row contains **21 unchanged feature columns, 16 metadata columns and `class_label`**, for 38 columns total. Metadata includes patient/record/channel, detected peak, original annotation row index, annotation sample/symbol, signed matching error and acquisition/window provenance. `annotation_index` is the row in the original `atr` event sequence, including non-beats; it is not the ordinal position after beat selection. `feature_columns.json` is the explicit numeric predictor allowlist; never select all numeric columns as predictors. No annotation or identifier is used to generate the 21 features.

### Verified subjects and holdout

The [official MIT-BIH directory](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm) documents **48 records from 47 subjects**, with **201/202 from one subject**. The released-data grouping is encoded explicitly in `RECORD_TO_PATIENT`; all other original records are single-record groups under that documented count. IDs such as `mitdb_subject_201_202` are dataset-derived pseudonymous subject keys, not hospital identifiers or identities inferred from demographics. Unknown recordings have no assumed patient mapping and are rejected.

The holdout permutes sorted patient keys with seed **42**, reserves `ceil(0.2 * patient_count)` test patients and accepts the first candidate having both classes in each set. Only class availability is checked; no feature values, class-ratio optimization or test-set/model performance selects the split. The actual full build accepted **candidate 1**. Records 201/202 are both in training. No scaling, imputation, oversampling, balancing or feature selection occurs before or after the split in this milestone. Undefined feature values remain missing.

The cached 118/119 smoke run generated **4264 supervised beats**. It intentionally stops before splitting: only one of these patients contributes class N, so both-class patient-separated training/testing cannot be obtained from those two records. No beat-wise substitute split is made. The full build below completes the required holdout.

### Actual dataset and EDA findings

**275 tests passed in 10.29 seconds**, including all 209 existing tests. The full pipeline processed **46 eligible recordings / 45 contributing patients**, excluding two MLII-incompatible records, and generated **100397 supervised beats**.

| Dataset | Patients | Recordings | Class 0 (N) | Class 1 | Total beats |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 45 | 46 | 74585 | 25812 | 100397 |
| Train | 36 | 37 | 58357 | 18870 | 77227 |
| Test | 9 | 9 | 16228 | 6942 | 23170 |

The full class balance is **74.29% / 25.71%**, or **2.8895:1** majority/minority. The split is exactly 80:20 **patients**; test beats comprise approximately 23.08%, because patient sizes differ. All patients are disjoint and both classes are present in each set. The test records are `106, 200, 203, 208, 212, 215, 219, 232, 234`; this list was not selected using model scores.

Of **105020 detections** and **105078 expert beat events** in eligible recordings, 104310 matched: **710 detections** and **768 expert beats** were unmatched. After matching, **3892** paced/unknown matches were excluded and **21** included matches lacked complete windows, leaving 100397 rows. Retention was **99.7259%** for N annotations versus **97.7987%** for selected abnormal annotations. APC `A` retention was **95.9544%**, so the exported data is not an unbiased sample of the annotation population. Only two `S` examples are retained; the included symbols `B/r/n` do not occur in the eligible annotation population. Binary class presence does not guarantee each subtype appears in each split.

EDA feature statistics, missingness by feature, class-conditional feature distributions and correlations use **training data only**. Test reporting is descriptive label/patient counts plus schema/alignment verification. There are **175** missing feature cells overall, including **141** in training and **34** in testing, preserved unchanged. No clinical/predictive conclusion is drawn from the EDA. Features retain offline future-RR context, and context may include excluded or unmatched detections even though those detections do not become labeled training rows.

Outputs in `results/dataset/`:

- Required tables: `heartbeat_dataset.csv`, `train.csv`, `test.csv`.
- Required manifests: `feature_columns.json`, `label_mapping.json`, `split_manifest.json`, `dataset_summary.json`.
- `dataset_schema.json`, `feature_definitions.csv`, `source_manifest.json`, `recording_audit.json`, and class/symbol coverage CSVs.
- `feature_statistics.csv`, `feature_missing_values.csv`, `train_feature_correlations.csv`, `train_correlation_pair_counts.csv`, descriptive label/patient-count CSVs and `eda_manifest.json`.
- **9 PNGs:** training correlation, three training feature-distribution panels, training missingness, overall/train/test class counts, annotation-symbol counts, counts per patient and annotation-class coverage.
- `verification.json`: all 100397 rows checked against source annotation indices/symbols and regenerated features; 46 independent matching-count checks, 144 file hashes, exact split reconstruction, training statistics and all plots verified.

The three large required dataset CSVs are generated locally and ignored by Git; compressed intermediates remain in `data/`. Small manifests, audits and plots remain reviewable. The final full build took **27.108 s** with no derived-cache hits; this is a single-run observation, not a performance guarantee.

This dataset supports the Milestone 6 heartbeat-level binary classification experiment above. It is **not clinical diagnosis or prospective cardiovascular risk prediction**. Lead/symbol exclusions, imperfect detection/matching, selected-record enrichment, correlated beats and patient distribution shifts limit interpretation. Preserve the manifest and use training-only preprocessing and patient-grouped validation. Dataset building itself performs no training, balancing, scaling, imputation or feature selection; learned imputation and LR scaling occur only inside the separate training pipelines.

## Semester VIII · external ECG validation and failure audit

The evaluator requires independently sourced, raw, unfiltered **MLII at 360 Hz in calibrated mV**, expert sample-level beat annotations and verified patient IDs. The available candidates failed one or more requirements. Standard lead II and generic ECG channel names do not establish MLII acquisition. The frozen filter, detector, segmentation, feature order, fitted imputer/scaler and classifier decision rule are versioned in the [protocol](results/external_validation/protocol_v1.json). [Eligibility review and internal audit findings](results/external_validation/FINDINGS.md)

Run from the repository root in the existing Python 3.14.4 environment.

```powershell
.\.venv\Scripts\python.exe validate_external.py --smoke
.\.venv\Scripts\python.exe validate_external.py
.\.venv\Scripts\python.exe audit_failures.py
.\.venv\Scripts\python.exe -m pytest -q
```

The smoke command generates deterministic synthetic WFDB inputs and labels its estimates as fixture verification. The command without an eligible manifest records a blocked primary status and exits 2. The audit reads the saved Milestone 6 predictions, test features and recording audit, then replays only record 212 from `data/mitdb/1.0.0/` for event-level and waveform verification. Keep the original `212.hea`, `212.dat` and `212.atr` from the [pinned MIT-BIH release](https://physionet.org/content/mitdb/1.0.0/) in that cache.

For a future compatible cohort, prepare a [cohort manifest](results/external_validation/cohort_manifest_example.json) before model scoring. Replace the example fields with official release, access, independence, patient grouping, electrode configuration, calibrated acquisition and annotation evidence. Predeclare the complete record inventory, including exclusions and any loader-development exposure. Records from one patient must share a stable pseudonymous ID. Declare each source event code with its documented meaning and rationale. Use `mapped_beat` with a single `canonical_symbol` for documented equivalents of N or a selected abnormal beat. Use `paced_beat`, `unknown_beat`, `unmappable_beat` or `non_beat` for the explicitly documented excluded categories.

Acquire unchanged source files through the dataset provider's authorized download method, such as its versioned release ZIP. Extract the original single-segment WFDB header, signal files and annotation file into `data/external_validation/<cohort_id>/<release>/` using the original basenames. Native WFDB ADC-to-mV decoding uses the header gain and baseline. If units are implicit in the official headers, supply release-specific documentation in `wfdb_default_mV_evidence`. Preserve the uniform original sample grid and initial polarity. The manifest review and eligibility checks precede scoring.

```powershell
.\.venv\Scripts\python.exe validate_external.py --manifest data/external_validation/cohort.json
```

Each attempt creates a fresh run directory in `results/external_validation/`. Optional `--name` fixes the suffix and refuses an existing run. Find version, model and input hashes, commands, status, per-record eligibility and aggregate outputs there. Raw inputs and compressed event/detection rows stay in the ignored `data/` cache. Keep any release with restricted data and its pseudonymous exports local in accordance with its terms. An eligible run reports matched-window classification, detection coverage, retention and end-to-end abnormal capture with different denominators, along with a descriptive MIT-BIH comparison. See [STUDY_GUIDE.md](STUDY_GUIDE.md#semester-viii--external-validation-design) for formulas and endpoint support.

## Semester VIII offline research demo

From the repository root with the existing MIT-BIH and NST caches:

```powershell
.\.venv\Scripts\python.exe -m streamlit run research_demo.py
```

Select record **106** and press **Run offline analysis**. The agent records the input, processing and scoring steps. Select any scored beat to see its waveform and the CNN score change from masking each 50 ms region. The saved comparison shows Logistic Regression and waveform CNN performance on the original patient holdout. The policy table shows a separate offline NST experiment. The original dashboard remains available through `app.py`.

To reproduce the CNN and RL outputs:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe train_waveform.py --smoke
.\.venv\Scripts\python.exe train_waveform.py
.\.venv\Scripts\python.exe experiment_rl.py
```

The generated checkpoint lives in `data/waveform_cnn.pt`. Plots and scores in the demo refer to the research heartbeat task. Sensor acquisition and validation are a later milestone. The shared `run_input(ECGInput)` entry point allows an acquisition adapter to reuse the offline processing and scoring. Continuous inference would also require causal processing and a compatible model contract.

## Milestone 10 ? Experimental adaptive filtration

Run `.\.venv\Scripts\python.exe benchmark_adaptive.py` from the repository root with the original MIT-BIH and NST cache. See [paired results](results/adaptive/comparison.csv) and [summary](results/adaptive/summary.json). The classifier continues to use its original fixed filter. The adaptive comparison evaluates waveform error and peak detection.

## Milestone 11 ? Adaptive filtering with the frozen CNN

Run the original holdout and the separate added-drift replay from the project root. Both require the cached MIT-BIH records and the saved waveform CNN.

```powershell
.\.venv\Scripts\python.exe benchmark_adaptive_cnn.py
.\.venv\Scripts\python.exe benchmark_adaptive_cnn.py --stress-drift
```

See [original holdout results](results/adaptive_cnn/summary.json) and [added-drift results](results/adaptive_cnn/stress_drift/summary.json). Each run also saves patient and filter decision CSVs. The demo continues to use the fixed filter.

## Milestones 12?13 ? Longitudinal cardiovascular risk feasibility

The locked target is the first adjudicated hospitalization for definite or probable acute decompensated heart failure within 365 days after ARIC Visit 5, in eligible adults without known baseline heart failure. [Protocol](results/longitudinal/protocol.json) ? [Dataset review and current blocker](results/longitudinal/COHORT_FEASIBILITY.md)

The patient-level auditor separates observed events, complete event-free follow-up, competing death, early censoring and unresolved timelines. Run a fictional smoke audit with `python audit_longitudinal.py --smoke --name my-fixture`. Follow the [input contract](results/longitudinal/INPUT_CONTRACT.md) when an approved ARIC release becomes available. An open MIMIC demo probe verified 92 clinical-to-ECG subject links. The probe lacks the specified outcome and follow-up. [Actual linkage counts](results/longitudinal/public_demo_linkage.json)

## Milestone 14 · Clinical ADHF competing-risk baseline

The estimator uses the seven approved Visit 5 predictors and two rates, one for ADHF hospitalization and one for competing death. It estimates day-365 ADHF cumulative incidence and compares against a constant training-set Aalen–Johansen estimate on whole held-out sites. Evaluation reports weighted AUROC, Brier score, calibration and paired patient bootstrap intervals. [Frozen analysis plan](results/longitudinal/risk_baseline/analysis_plan.json)

```powershell
.\.venv\Scripts\python.exe train_longitudinal_risk.py --smoke --name my-risk-smoke
.\.venv\Scripts\python.exe train_longitudinal_risk.py --name my-primary-status
```

The first command runs end to end on fictional timelines. The second records the missing-source status and exits 2. Choose fresh names for reruns.

After approval, normalize the release under `data/longitudinal/approved/<bundle>/` and run the cohort audit. Add `risk_sites.csv` with exact columns `patient_id,site_id`, one row per audited patient. Prepare `risk_design.json` from the [template](results/longitudinal/risk_baseline/risk_design.template.json), documenting site and calendar provenance and predeclaring whole held-out sites from metadata. Enter the hashes of the exact normalized `manifest.json` and `risk_sites.csv`. Use the official BioLINCC ARIC study URL for `source_url`. The real run rechecks the audit and feasibility safeguards and stores its outputs, fitted model and row-level data in the ignored local data tree. [Audit input contract](results/longitudinal/INPUT_CONTRACT.md) · [BioLINCC ARIC](https://biolincc.nhlbi.nih.gov/studies/aric/)

```powershell
.\.venv\Scripts\python.exe audit_longitudinal.py --bundle aric-v5 --name first-review
.\.venv\Scripts\python.exe train_longitudinal_risk.py --bundle aric-v5 --name first-risk-run
```

## Milestone 15 · Does baseline ECG add value?

The primary comparison fits clinical-only and clinical-plus-ECG with identical development and test patients on the frozen Milestone 14 site split. The full-cohort analysis uses the frozen clinical estimate wherever a usable ECG is unavailable. It reports coverage, IPCW AUROC, Brier score, calibration and paired uncertainty. The ECG inputs are source-reviewed structured measurements from the contemporaneous resting 12-lead exam. [Analysis plan](results/longitudinal/ecg_augmentation/analysis_plan.json) · [Input contract](results/longitudinal/INPUT_CONTRACT.md#milestone-15-ecg-measurements)

Run the fictional workflow from the repository root using fresh names. The first command creates the local Milestone 14 checkpoint and cohort required by the second.

```powershell
.\.venv\Scripts\python.exe train_longitudinal_risk.py --smoke --name my-risk-fixture
.\.venv\Scripts\python.exe train_ecg_augmentation.py --smoke --clinical-run my-risk-fixture --name my-ecg-fixture
```

The real workflow requires the approved Visit 5 bundle, its matching completed real clinical baseline, and the reviewed ECG export. A no-bundle invocation records blocked status and exits 2. Real run outputs stay under `data/longitudinal/private_ecg_risk_runs/`.

```powershell
.\.venv\Scripts\python.exe train_ecg_augmentation.py --name my-ecg-status
.\.venv\Scripts\python.exe train_ecg_augmentation.py --bundle aric-v5 --clinical-run first-risk-run --name first-ecg-run
```

## Next milestones

| Milestone | Research objective | Dependency |
| --- | --- | --- |
| 16 | Validate and audit the resulting risk model in an independent outcome cohort. Compare discrimination, calibration and supported patient subgroups, and verify local explanations. | Independent, equivalently ascertained ADHF outcomes and an adequate number of events. |
| 17 | Integrate the specified ECG sensor and benchmark signal quality, timing and acquisition compatibility against a reference. | Confirmed hardware and acquisition specifications. Hardware verification can start independently of outcome-cohort access. |

## Public-data pathway ? NHEFS heart failure hospitalization

CardioAI can run a clinical risk baseline on the public CDC NHANES I Epidemiologic Follow-up Study (NHEFS). The files used here download directly from CDC without an account. The outcome is the first documented admission with ICD-9-CM 428 in a hospital abstract after baseline, with death before admission handled as a competing event. This historical pathway runs separately from the ARIC Visit 5 analysis. [CDC public files](https://wwwn.cdc.gov/nchs/nhanes/nhefs/#Public_Use_Data_Files_and_Documentation)

From the project root, use the existing virtual environment. The command downloads missing CDC files into the ignored local cache, then runs the cohort audit, training and evaluation.

```powershell
.\.venv\Scripts\python.exe train_nhefs_risk.py --download
```

The original first-wave analysis had insufficient development events at one and five years. The exploratory 3,650-day analysis extended observation through consecutive completed interviews. It trained on 2,571 participants examined in 1971?73 and evaluated 2,614 participants examined in 1974?75. The time-dependent AUROC was 0.8463 and the Brier score was 0.02659. In the highest score group, mean estimated risk was 4.48% and observed cumulative incidence was 11.66%. The model uses baseline clinical variables and requires separate validation before any present-day application. [Findings and study limits](results/longitudinal/nhefs/FINDINGS.md) ? [Metrics](results/longitudinal/nhefs/metrics.json)

## Milestone 16 - NHEFS risk recalibration

Run this after the original NHEFS clinical baseline has been created. It uses the cached CDC source files and the checksum-verified baseline checkpoint.

```powershell
.\.venv\Scripts\python.exe recalibrate_nhefs_risk.py
```

A probability correction fitted on development patients lowered the historical held-out Brier score from **0.02659 to 0.02599**. In the highest-score group, predicted risk moved from **4.48% to 7.72%** against **11.66%** observed. The cohort-wide mean moved farther from the observed incidence. These results describe an exploratory historical comparison. [Detailed findings](results/longitudinal/nhefs/FINDINGS.md#milestone-16-development-only-recalibration) | [Calibration plot](results/longitudinal/nhefs/recalibration/calibration.png) | [Semester VIII roadmap](PROGRESS.md#semester-viii-roadmap-after-the-nhefs-baseline)

## Milestone 17 - Feasibility of adding baseline ECG

Run the ECG linkage audit after generating the original NHEFS clinical baseline. `--download` caches the public CDC ECG files and layouts under `data/longitudinal/nhefs_cdc/`. The audit verifies the frozen baseline input hashes and outcome counts and saves only aggregate results.

```powershell
.\.venv\Scripts\python.exe audit_nhefs_ecg.py --download
```

For the 3,650-day coded HF hospitalization outcome, **1,704/2,571** development and **2,007/2,614** evaluation participants had usable archived measurements. Both partitions met the prespecified outcome and follow-up floors. The records support a retrospective ECG study. The exam-day comparison requires evidence that the ECG measurements were available at baseline. The public release provides later Novacode measurements, so incremental predictive value remains unmeasured. [Findings](results/longitudinal/nhefs/FINDINGS.md#milestone-17-baseline-ecg-feasibility) | [Analysis plan](results/longitudinal/nhefs/ecg_augmentation/analysis_plan.json) | [Cohort audit](results/longitudinal/nhefs/ecg_augmentation/cohort_audit.json)

## Milestone 18 - Independent validation of NHEFS risk

The evaluator loads the frozen 3,650-day clinical checkpoint and probability mapping after checking their hashes. ARIC Visit 4 is the candidate for the later independently recruited cohort. Scoring requires an approved release that supports the original ICD-9-CM 428 inpatient endpoint, compatible baseline inputs, all-cause death and documented hospital surveillance. Real validation metrics remain pending. [Source review, input contract and commands](results/longitudinal/nhefs/independent_validation/FINDINGS.md)

Run the fictional verification after the frozen artifacts are present. Choose a unique run name for each invocation.

```powershell
.\.venv\Scripts\python.exe validate_nhefs_transfer.py --smoke --name milestone18-check
```
