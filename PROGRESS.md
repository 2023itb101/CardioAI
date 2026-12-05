# CardioAI progress

## Milestone 1 — completed implementation and synthetic verification

Verified on **2026-11-30** using the existing `.venv`, Python **3.14.4**. No datasets were downloaded and no clinical or experimental patient results are claimed.

### Completed

- Created `src/__init__.py`, `src/preprocessing.py`, `src/signal_quality.py`, `src/visualization.py`, `tests/test_preprocessing.py`, `data/`, `results/` and `demo_filter.py`.
- Implemented configurable sampling frequency; separate fourth-order 0.5 Hz high-pass and 40 Hz low-pass Butterworth defaults; combined SOS forward-backward processing; optional 50/60 Hz notch, disabled by default.
- Added parameter, dimension, finite-sample and padding-length validation, preservation of the original input and measured processing time.
- Implemented single-channel CSV loading, Welch PSD, configurable flatline/variation heuristics and clipping checks only with known ADC limits.
- Added deterministic seeded NeuroKit2 synthesis with configurable baseline wander, DC offset, high-frequency sinusoidal noise and optional 50 Hz interference.
- Saved waveform/PSD plots, signals, full-recording SNR/RMSE/Pearson metrics, separately labelled interior metrics and clean-signal distortion measurements.
- Added pinned `requirements.txt`, `.gitignore`, `pytest.ini`, README usage instructions and mathematical explanations in `STUDY_GUIDE.md`.

### Actual automated test results

Final command:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**51 passed in 7.72 seconds**, exit code 0. The suite covers all source modules, the public package imports and CSV demo integration. Checks include:

- Valid signals at 100/250/360/500 Hz; read-only input preservation; output shape, finite samples and timing.
- Invalid sampling/cutoff/notch parameters; invalid dimensions, lengths, sample types, NaN and infinities; exact padding boundaries.
- Baseline/high-frequency noise attenuation, DC removal, clean in-band distortion and 50/60 Hz notch-frequency suppression.
- Known PSD peak/power; CSV parsing and invalid inputs; flatline/clipping/variation indicators; reference metric formulas and special cases.
- Saved PNG signatures, CSV demo outputs, and reproducibility/distortion of a clean NeuroKit2 ECG.

The first run had **45 passed, 2 failed, 3 errors**. Corrections: added IQR fallback when MAD is zero, changed the notch check to measure the notch-frequency component rather than unrelated slow boundary transients, and configured workspace pytest scratch storage because the system temp directory denied access. The subsequent run passed 50 tests in 7.00 seconds. Added a clean synthetic ECG reproducibility/distortion check; the final 51-test result above supersedes earlier runs.

### Actual demo results

Executed successfully:

```powershell
.\.venv\Scripts\python.exe demo_filter.py
.\.venv\Scripts\python.exe demo_filter.py --mains-amplitude 0.2 --notch 50 --output-dir results/mains_demo
```

Each produced 7500 samples (30 seconds at 250 Hz, seed 42). Full-recording metrics use the original unfiltered clean reference, including its baseline:

| Configuration | Stage | SNR (dB) | RMSE (arbitrary units) | Pearson r |
| --- | --- | ---: | ---: | ---: |
| Default, no notch | Before | -8.964819 | 0.475657 | 0.405246 |
| Default, no notch | After | 5.113752 | 0.094051 | 0.915791 |
| 50 Hz interference, 50 Hz notch | Before | -9.332695 | 0.496236 | 0.382517 |
| 50 Hz interference, 50 Hz notch | After | 5.120312 | 0.093980 | 0.916702 |

Latest measured validation/copy/filter time was **0.000595 seconds** for the default and **0.000789 seconds** for the mains demo. These are single-run wall-clock observations, not a performance benchmark or real-time guarantee. Timing varies between runs.

Default interior metrics, excluding three seconds at each edge: SNR **-8.986979 → 6.479252 dB**, RMSE **0.479743 → 0.080853**, Pearson **0.406520 → 0.980788**. Default clean-reference filtration alone has full-recording RMSE **0.092287**, Pearson **0.921439** and SNR **5.278282 dB**, exposing baseline removal, waveform changes and edge effects even without added noise.

Generated files in both `results/` and `results/mains_demo/`:

- `ecg_comparison.png`
- `psd_comparison.png`
- `ecg_signals.csv`
- `metrics.json`

Verification reloaded both signal CSVs, checked shape `(7500, 4)`, finite values and 1/250-second sample spacing, recomputed the filtered signals and all full-recording before/after metrics, and matched the saved values. Both PNGs in each directory have valid PNG signatures. The default waveform and PSD plots were visually inspected: baseline/high-frequency suppression is visible; startup transient and residual differences from the clean reference remain. CSV end-to-end processing is separately verified by pytest using a temporary file, with unavailable reference metrics stored as `null`.

### Limitations

- Synthetic engineering validation only; no clinical validation, patient data evaluation or hardware verification.
- Default 0.5–40 Hz bandwidth is intended for rhythm analysis. It changes baseline/morphology and is not a diagnostic-fidelity claim.
- Forward-backward filtering is offline and requires future samples; it is not continuous real-time processing. Padding does not remove all boundary effects. The numerical minimum recording length is not a scientifically sufficient duration.
- Quality indicators are unvalidated heuristics. The default filtered synthetic ECG triggers the variation flag (ratio approximately 11.99), despite its clean rhythm structure; calibration is needed. ADC clipping remains unknown without limits and units.
- DC power does not exclude environmental mains coupling. Notch selection must follow acquisition evidence; sensor/microcontroller/ADC specifications remain unknown.
- CSV assumes uniformly sampled values at the supplied frequency; it does not infer timestamps, resample, interpolate missing data or recover aliasing.
- Fixed-seed reproduction assumes compatible dependency versions; exact runtime is not reproducible. No claims extend to ECG abnormality classification or future cardiovascular risk prediction.

### Pending work — later milestones, not implemented

- Completed by Milestone 2 below: initial paired MIT-BIH/NST acquisition and filtration validation. Broader patient/noise validation remains pending.
- Confirm sensor, microcontroller, ADC units/limits, acquisition frequency and anti-aliasing; calibrate quality thresholds.
- R-peak detection, segmentation, features, dataset preparation/EDA, baseline classification, evaluation and Streamlit dashboard.
- Prevent patient-level leakage in future model development; distinguish abnormality labels from future cardiovascular risk outcomes.
- Semester 2: explainable AI, agentic AI, reinforcement learning and personalized cardiovascular risk prediction.

## Milestone 2 — completed paired real-ECG acquisition and filtration validation

Executed on **2026-11-30** using the existing **Python 3.14.4** environment, **WFDB 5.10.0**, NumPy 2.5.5 and SciPy 1.18.1. The Milestone 1 implementation and results above remain a historical record. No working Milestone 1 source module was changed.

### Completed implementation

- Added `src/dataset_loader.py`, `src/evaluation.py`, `benchmark_filters.py`, `tests/test_dataset_loader.py`, and `tests/test_evaluation.py`; added the installed WFDB version to `requirements.txt`.
- Downloaded and locally cached MIT-BIH references 118/119 plus all six NST SNR variants each: −6, 0, 6, 12, 18 and 24 dB. **14 records / 42 files / 29,968,451 bytes** are cached under `data/mitdb/1.0.0/` and `data/nstdb/1.0.0/` and ignored by Git.
- Verified both named leads MLII/V1, mV units, 360 Hz, 650000 samples, decoded digital checksums and initial samples. Saved SHA-256 provenance for every file.
- Verified initial and later quiet waveform alignment up to constant offsets; removed only the fixed initial **−5.12 mV** difference from each full NST signal. Subsequent quiet shape discrepancies were at most **3.553e-15 mV** in this run (roundoff). No lag, resampling, gain adjustment or noisy-window fitting was used.
- Audited copied annotations. Record 118 sample positions agree exactly. All six 119 variants have matching annotation counts/symbols but **35 changed positions, up to 31 samples**, versus the current reference. Metadata records this discrepancy; waveform alignment is verified separately. PhysioNet documents historical corrections to 119 annotations.
- Compared per-stage orders 2/4/6 using a small SOS-design adapter inheriting the existing engine's filtering, validation, timing and PSD. Default 0.5/40 Hz cutoffs are fixed, and primary notch is disabled.
- Filtered complete records before selecting the documented initial 300-second learning interval and alternating 120-second noisy/quiet intervals. Kept all transitions, boundaries and the final partial noisy interval. Each record contains **282800 noisy samples** and 367200 other samples.
- Saved both individual-interval and sample-pooled metrics, separately labelled absolute and mean-centered comparisons, and original-reference distortion controls. Nominal SNR is a condition label, not an assumed measured input SNR.
- Executed a separate controlled **50 Hz / 0.1 mV peak** experiment comparing order 4 with and without a matching Q=30 notch. This does not claim mains was intrinsically present in the native recordings or that DC power prevents coupling.

### Executed commands and actual tests

```powershell
.\.venv\Scripts\python.exe benchmark_filters.py --download-only
.\.venv\Scripts\python.exe -u benchmark_filters.py --offline --mains-experiment
.\.venv\Scripts\python.exe benchmark_filters.py --offline --download-only
.\.venv\Scripts\python.exe -m pytest -q
```

The initial sandboxed WFDB network attempt failed with `ConnectionError` resolving the PhysioNet version. A permitted network execution then downloaded the requested data successfully. Local executable recovery command if internet access fails elsewhere:

```powershell
.\.venv\Scripts\python.exe benchmark_filters.py --download-only
```

The first Milestone 2 test run had **85 passed, 2 failed**. It identified signed/unsigned checksum representation differences and the actual 119 annotation-position mismatch. Fixed checksum comparison modulo 65536; changed annotation handling to audit differences independently of quiet-waveform alignment. The next run had **87 passed in 10.43 seconds**. Added a summary negative-result preservation test. **Final result: 88 passed in 11.81 seconds, exit code 0**, including the original 51 tests and the optional real-cache integration check (not skipped in this session).

New tests cover record-name mapping, network-free cache reuse, missing cache/download failure/version handling, mV calibration, channel-name selection, invalid metadata, non-finite samples, waveform shifts/quiet mismatches, annotation auditing, physical WFDB decoding, checksum corruption, all 24 actual paired channels, exact protocol coverage, negative SNR changes, mean-centering, sample-based pooling, whole-record filtering order, stable SOS orders/notches, default-engine equivalence and CSV/JSON non-finite serialization. The offline download-only command also revalidated all cached pairs successfully. `git diff --check` passed (only standard LF/CRLF conversion notices).

### Actual experimental results

Each table row below describes 24 pooled noisy cases: two references × two leads × six nominal SNRs. Ranges are descriptive repeated-case statistics, not confidence intervals or independent-patient estimates.

| Order per stage | Absolute SNR improvement range (dB) | Mean across case improvements (dB) | Negative cases | Output RMSE range (mV) |
| --- | ---: | ---: | ---: | ---: |
| 2 | −16.638404 to +12.569655 | +1.097656 | 9/24 | 0.564633–3.478631 |
| 4 | −16.577340 to +12.384830 | +1.067746 | 9/24 | 0.556361–3.564137 |
| 6 | −16.532668 to +12.374390 | +1.084639 | 9/24 | 0.551920–3.573075 |

Case-mean improvements above are arithmetic descriptions across conditions; actual pooled sample SNR in the exported rows is recomputed from the samples, not averaged from interval dB values. No universally best order is claimed.

Order-4 absolute improvement ranges across the four reference/lead combinations at each nominal level:

| Nominal NST SNR (dB) | Measured improvement range (dB) |
| ---: | ---: |
| −6 | +8.409740 to +12.384830 |
| 0 | +7.329010 to +10.690706 |
| 6 | +2.188469 to +7.099999 |
| 12 | −3.643899 to +1.997464 |
| 18 | −9.830534 to −3.587959 |
| 24 | −16.577340 to −9.264284 |

Input SNR over these noisy cases ranged **−19.862150 to +17.516811 dB**, differing from nominal labels because our reference-energy definition, retained offsets and evaluation intervals differ from NST's calibration. Order-4 output correlation ranged **0.105206–0.936672**. Secondary centered SNR improvement still ranged **−11.347984 to +9.992088 dB**. At higher nominal SNR, filtering can introduce more reference error than it removes; the negative results are retained.

Clean-reference order-4 distortion over the noisy schedule, with no added noise:

| Reference / lead | Absolute RMSE (mV) | Centered RMSE (mV) | Pearson correlation |
| --- | ---: | ---: | ---: |
| 118 / MLII | 0.876642 | 0.134407 | 0.946947 |
| 118 / V1 | 0.547276 | 0.197795 | 0.805025 |
| 119 / MLII | 0.867321 | 0.155138 | 0.956624 |
| 119 / V1 | 0.585363 | 0.237101 | 0.788231 |

Order 4 also worsened absolute SNR in **10/24** pooled later-noise-free cases (range **−17.961691 to +18.590719 dB**). All 24 learning-period cases have negative improvement against nearly exact input reference matches; their approximately 300 dB input SNR and extreme negative differences are floating-point/near-zero-error effects, not physical recording-performance estimates. Reference-control input SNR and improvement may be infinite and are saved as null/blank; RMSE remains interpretable.

In the separately injected 50 Hz experiment, notch output SNR exceeded the no-notch counterpart in **24/24** pooled noisy cases by **0.000233–0.028301 dB** (mean **0.008620 dB**). The effect is small with the 40 Hz low-pass already active and cannot justify a universal notch recommendation.

Primary full-record filter timings ranged **0.010519–0.023003 seconds** across the 72 record/lead/SNR/order cases. These single-run wall-clock measurements include validation/copy/filter only. They are repeated in interval rows, not additive; they are not a real-time guarantee or robust speed benchmark.

### Generated and verified artifacts

Under `results/benchmark/`:

- `measurements.csv` / `measurements.json`: **1224 rows**.
- `reference_distortion.csv` / `reference_distortion.json`: **204 rows**, controls not duplicated across nominal variants.
- `mains_experiment.csv` / `mains_experiment.json`: **816 rows**, separately labelled controlled interference.
- `metadata.json`: configuration, methodology, all 24 paired-channel alignment audits, versions and 42 cached-file hashes.
- `summary.json`: case ranges/counts and controlled-notch SNR difference summary.
- `verification.json`: actual independent artifact-check results.
- `snr_improvement.png`, `rmse.png`, `filter_order_comparison.png`.
- `examples/<NST record>_<lead>/ecg_comparison.png` and `psd_comparison.png`: **48 example PNGs**, plus the three summary plots = **51 PNGs**.

Verification matched every exported CSV cell to its JSON counterpart, checked all **42** cache file sizes/hashes, independently rebuilt the protocol mask and directly recomputed input/output SNR, improvement, output RMSE and Pearson correlation for all **72** pooled noisy cases, and decoded all **51** PNGs. All checks passed. `summary.json` also matched recomputation. The SNR comparison figure and a 118e24/MLII waveform figure were visually inspected; the loss of reference baseline is plainly visible, consistent with the documented absolute-metric failures. Raw ECG arrays were not printed into the AI context.

### Limitations and pending work

- These preconstructed NST records primarily test electrode motion and use **only two underlying reference recordings**. Noise variants, leads and intervals are not independent patients. No general clinical validation, diagnostic-fidelity claim or cardiovascular-risk result follows.
- Fixed-offset calibration assumes the documented first five minutes are free of added noise and verifies waveform agreement there; later retained offsets are included in absolute metrics. Separate centered metrics expose but do not solve reference-definition limitations. Nominal NST SNR cannot be equated with measured input SNR.
- 0.5–40 Hz is a rhythm-analysis bandwidth; baseline/morphology distortion and residual in-band artifact remain. Offline zero-phase processing still requires future samples and has boundary/transition effects.
- Pure baseline-wander/muscle-noise experiments, broader patient coverage, bandwidth sensitivity, repeated performance timings and hardware validation remain pending. ADC specifications, anti-aliasing and actual environmental interference are still unconfirmed.
- Keep all derivatives of each reference/patient together for future evaluation splits. Do not treat six variants as six independent subjects.
- Milestone 3 below completes initial R-peak detection and fixed-window segmentation. Features, EDA, classification and dashboard remain later work. Semester 2 agentic AI, explainability, reinforcement learning and personalized cardiovascular risk prediction remain unimplemented.

## Milestone 3 — R-peak detection and heartbeat segmentation

Implemented and executed on **2026-11-30** with the existing **Python 3.14.4**, **NeuroKit2 0.3.0**, **WFDB 5.10.0**, NumPy 2.5.5 and SciPy 1.18.1 environment. Milestone 1/2 source modules were **not modified**. No dependencies were installed and no recordings were downloaded for this milestone.

### Completed

- Added `src/rpeak_detection.py`, `src/segmentation.py`, `benchmark_rpeaks.py`, `tests/test_rpeak_detection.py` and `tests/test_segmentation.py`.
- Reused the existing filter engine, dataset loader, finite-sample validation, NST interval definitions and CSV/JSON export utility.
- Implemented the documented NeuroKit `ecg_peaks(method="neurokit", correct_artifacts=False)` method with its installed defaults. No NeuroKit cleaning, artifact correction, polarity adaptation or test-record parameter tuning occurs.
- Made preprocessing explicit: direct raw detection by default; `filter_raw=True` requests one existing-engine pass for raw input; explicitly filtered input cannot request a second preprocessing pass. Benchmark raw/filtered branches perform zero/one engine passes respectively.
- Returned sorted unique original-grid peak indices, RR in seconds/ms, average heart rate `60/mean(RR seconds)`, status and measured processing time. Empty/one-peak detections have empty RR and undefined (`None`) rate. Invalid ECG raises clear errors; constant/short valid signals return safe detection statuses.
- Implemented copied heartbeat windows with configurable 200 ms pre / 400 ms post defaults, explicit half-up sample rounding, retained original peak/start/stop samples and skipped-boundary counts. At 360 Hz windows have **216 samples**, with the peak at column **72**.
- Added WFDB expert annotation selection retaining only the 19 documented beat symbols. Actual reference 118: **2278 beats** (`R=2166`, `A=96`, `V=16`), excluding 23 non-beats. Reference 119: **1987 beats** (`N=1543`, `V=444`), excluding 107 non-beats.
- Used current MIT-BIH expert beat positions consistently for both references and NST variants. The loader's known 119 annotation differences (35 positions, maximum 31 samples) remain in metadata; no samples are relocated to improve scores.
- Added inclusive **150 ms** default one-to-one chronological matching, TP/FP/FN, precision/recall/F1 and signed/absolute/RMSE/percentile timing errors. Matching maximizes count without minimizing timing error.
- Detected and matched full recordings first. Stratified NST matches by the documented intervals: matched TP/FN use the expert time; unmatched FP uses the detection time. No artificial rematching at interval boundaries. RR/rate use consecutive full-record detections.
- Evaluated **56 runs**: 14 cached recordings × MLII/V1 × raw/filtered. Reference controls use full-record metrics; NST reports full, individual intervals and pooled interval types.
- Saved metrics, detection indices, segment centers, all RR intervals, fixed-window peak overlays, individual heartbeat plots, RR plots and noise-level performance figures. Updated README and STUDY_GUIDE with formulas, selection criteria, algorithm explanation and limitations.

### Actual commands and automated results

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -u benchmark_rpeaks.py
```

First full suite: **140 passed in 9.54 seconds**, exit code 0. Added a test ensuring descriptive summaries preserve negative F1 changes and pool event counts, then reran the complete suite: **141 passed in 9.51 seconds**, exit code 0. No failures occurred in these Milestone 3 test runs. The final total includes all **88** existing tests and **53** new cases; the existing real-cache integration check ran without skipping.

New tests cover reproducible valid synthetic ECG at 100/250/360 Hz, invalid frequencies/samples, flat/short input, no/one-peak detection, sorted unique results, input preservation, explicit one-pass preprocessing, RR formulas, average-rate convention, inclusive tolerance, duplicate-event rejection, one-to-one TP/FP/FN/timing calculations, empty matching, optimal match cardinality against a separate dynamic program, valid-beat annotation selection, boundary-crossing stratification, negative-result summaries, sample-duration conversion, custom/half-up windows, exact original-slice alignment, incomplete boundaries, empty segments, invalid locations and overlapping windows.

The full offline benchmark completed twice successfully, with identical event counts and scores. The second run generated the final summaries and artifacts listed below. No thresholds, detector settings, cutoffs, tolerance or windows were changed in response to performance results. Timing varied between runs as expected.

### Actual experimental findings

The following micro scores sum TP/FP/FN over the **two references and both leads**, using only protocol-labelled noisy intervals, then calculate precision/recall/F1. These four lead observations are correlated, not four independent patients. Each row uses **3712 expert beats** across the pooled noisy portions.

| Nominal SNR (dB) | Input | TP | FP | FN | Precision | Recall | F1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| −6 | Raw | 1565 | 1924 | 2147 | 0.448553 | 0.421606 | 0.434662 |
| −6 | Filtered | 2008 | 2136 | 1704 | 0.484556 | 0.540948 | 0.511202 |
| 0 | Raw | 2874 | 1354 | 838 | 0.679754 | 0.774246 | 0.723929 |
| 0 | Filtered | 3037 | 1513 | 675 | 0.667473 | 0.818157 | 0.735173 |
| 6 | Raw | 3551 | 695 | 161 | 0.836317 | 0.956627 | 0.892435 |
| 6 | Filtered | 3522 | 820 | 190 | 0.811147 | 0.948815 | 0.874596 |
| 12 | Raw | 3683 | 291 | 29 | 0.926774 | 0.992188 | 0.958366 |
| 12 | Filtered | 3674 | 339 | 38 | 0.915525 | 0.989763 | 0.951197 |
| 18 | Raw | 3711 | 83 | 1 | 0.978123 | 0.999731 | 0.988809 |
| 18 | Filtered | 3712 | 103 | 0 | 0.973001 | 1.000000 | 0.986316 |
| 24 | Raw | 3712 | 18 | 0 | 0.995174 | 1.000000 | 0.997581 |
| 24 | Filtered | 3712 | 26 | 0 | 0.993044 | 1.000000 | 0.996510 |

Across the **24** individual reference/lead/noise cases, filtered F1 **improved in 9, tied in 1 and worsened in 14**. Changes ranged **−0.026662 to +0.165940**. The largest decrease was 119e06/V1 (**0.944536 raw → 0.917874 filtered**). All four +6 dB cases worsened. The aggregated precision at 0 dB also worsened despite improved recall/F1. These negative findings are retained; no claim that filtration always improves detection is made.

Original-reference full-record controls:

| Reference / lead | Input | TP / FP / FN | F1 | Matched MAE (ms) |
| --- | --- | --- | ---: | ---: |
| 118 / MLII | Raw | 2276 / 1 / 2 | 0.999341 | 4.678041 |
| 118 / MLII | Filtered | 2277 / 1 / 1 | 0.999561 | 3.665886 |
| 118 / V1 | Raw | 2274 / 4 / 4 | 0.998244 | 12.437702 |
| 118 / V1 | Filtered | 2276 / 4 / 2 | 0.998684 | 12.861258 |
| 119 / MLII | Raw | 1987 / 0 / 0 | 1.000000 | 1.909635 |
| 119 / MLII | Filtered | 1987 / 0 / 0 | 1.000000 | 1.817368 |
| 119 / V1 | Raw | 1987 / 0 / 0 | 1.000000 | 23.102947 |
| 119 / V1 | Filtered | 1987 / 0 / 0 | 1.000000 | 23.382542 |

Perfect 119 event counts apply only to this method/recording/tolerance; the larger V1 timing error shows why F1=1 does not establish exact localization. Filtered reference average heart rates were **75.739521 bpm** (118 MLII), **75.805930 bpm** (118 V1), and **66.049249 bpm** (both 119 leads), using the stated detected-RR formula. These are uncorrected research outputs, not clinical measurements.

There were **122941 detections**, **122941 complete segments**, **0 actual boundary skips**, and **122885 consecutive RR intervals** across all runs. Zero observed skips does not demonstrate boundary handling by itself; dedicated boundary tests verify it. Full-record detection time in the final run ranged **0.043408–0.078534 seconds**, including validation/copy and detection but excluding the separately measured prior filtration, plotting, matching and I/O. Do not sum repeated full-record timings across interval rows.

### Generated artifacts and verification

In `results/rpeaks/`:

- `metrics.csv` / `metrics.json`: **872 rows** (8 reference-control rows plus 48 NST runs × 18 full/interval/pooled rows).
- `noise_summary.csv` / `noise_summary.json`: **12** micro-count summary rows; `summary.json`: summaries and all 24 paired F1 changes.
- `detections.json`: **56 runs**, including all detected indices, retained segmentation centers, rates and counts.
- `rr_intervals.csv`: **122885 rows**, with original first/second peak samples and RR seconds/ms.
- `metadata.json`: fixed settings, method, annotation/alignment audits, file hashes and limitations.
- `precision_comparison.png`, `recall_comparison.png`, `f1_score_comparison.png`, `reference_performance.png`.
- `examples/<record>_<lead>/ecg_peaks.png`, `rr_intervals.png`, `heartbeat_segments.png`: **84** example PNGs, plus four summary figures = **88 PNGs**.
- `verification.json`: actual independent artifact checks.

Verification passed for every exported metric/summary CSV cell against JSON (**872 + 12 rows**), all **56** repeated detections, all **122941** heartbeat slices against original sample windows and all **122885** RR rows. An independent SciPy sparse bipartite maximum matcher confirmed full-record TP cardinality in all **56** runs. Full-record, interval and pooled TP/FP/FN totals agree; independently constructed noisy-interval masks agree with the saved stratification. All **42** source-file hashes matched and all **88** PNGs decoded. Saved summaries matched recomputation. The F1 comparison, 119e_6/V1 peak overlay and 118/MLII segmented-heartbeat figures were visually inspected. `git diff --check` passed with only standard LF/CRLF notices; diffs confirmed that the existing source modules were unchanged.

Waveform displays use fixed 30–40 s reference and 330–340 s NST views. Heartbeat figures show the first three complete detections per variant independently; for NST these are in the learning interval and do not illustrate noisy-period morphology. RR figures show the complete uncorrected detected sequence. All locations retain the original sample grid. Raw ECG arrays were never printed into AI context.

### Limitations and pending tasks

- Only **two underlying reference ECGs**, repeated leads/noise variants and primarily electrode-motion contamination; no independent patient-level or general clinical validation.
- Direct raw detection intentionally bypasses recommended cleaning. The filtered branch uses a fixed rhythm-analysis passband and may introduce morphology changes or worsen detections.
- Positive local maxima and the fixed 300 ms spacing can fail for inverted/biphasic/atypical or closely spaced beats. No post-result polarity/threshold tuning was performed.
- Expert fiducial positions need not coincide with the same local maximum on both leads. A 150 ms tolerance can conceal timing errors; timing summaries include matched events only.
- RR/rate and windows inherit missed/extra detections and ectopic beats. Windows may overlap or capture partial/adjacent cycles; segmentation does not classify beats or establish physiological boundaries.
- Invalid empty ECG is rejected; an empty detected-peak list is valid. Undefined rates/timing use null/blank, while zero-denominator precision/recall/F1 use zero by documented convention.
- Keep all derivatives of a reference/patient together in any future split. Broader records, artifact types and independent validation remain pending.
- Milestone 4 below adds feature extraction and descriptive RR variability with caller-validated NN support. Dataset preparation/EDA, baseline classification/evaluation and dashboard remain future milestones; Semester 2 scope remains unimplemented.

## Milestone 4 — ECG feature extraction and recording-level variability

Implemented and executed on **2026-11-30**, using the existing **Python 3.14.4** environment. Pandas **3.1.1** was already installed and was added to `requirements.txt` as a direct dependency. No packages were installed, no new recordings were downloaded and no working Milestone 1–3 source files were modified.

### Completed implementation

- Added `src/feature_extraction.py`, `src/hrv.py`, `demo_features.py`, `tests/test_feature_extraction.py` and `tests/test_hrv.py`.
- Reused the existing filter, R-peak detector, segmenter, dataset loader, peak/sample validation, RR calculation and JSON serialization helper. No implicit second filtering or NeuroKit cleaning occurs.
- Added **7 temporal features**: previous RR, next RR, previous/next RR ratio, local mean, local sample SD, previous-RR deviation from local mean and local heart rate. Context counts and minimum interval count are configurable. Defaults use up to five prior and five future intervals, with at least two for local mean/rate and sample SD.
- Added **14 morphology/statistics features**: detected-R amplitude, maximum, minimum, peak-to-peak amplitude, mean, median, population SD/variance, discrete energy, RMS, population skewness, excess kurtosis, fixed-region energy and its fraction of total energy.
- Fixed-region defaults are **50 ms before / 50 ms after** the detected peak. At 360 Hz the region is **36 samples** (`[54:90)` in the default heartbeat). This does not estimate clinical QRS duration. Incomplete regions and undefined moments/ratios remain missing.
- Implemented a DataFrame pipeline with **21 feature columns** and **10 separate metadata columns**, including recording/channel, original peak/time, fs, amplitude unit, original segment bounds and availability counts/flags. No annotation labels enter extraction. CSV exports include a separate schema because DataFrame attributes do not survive CSV.
- Verified supplied segment arrays against the original ECG and retained peak grid. The full detected peak sequence supplies RR context even if some segmentation boundary windows were omitted. Invalid/non-finite samples, zero/duplicate/unordered peak intervals and misalignment are rejected, rather than repaired or imputed.
- Implemented recording mean interval/rate, sample interval SD, RMSSD and >50 ms successive-change percentage. Default outputs are explicitly **RR variability (SDRR/pRR50)**; **SDNN/pNN50 stay missing** unless the caller supplies validated NN intervals.
- Supported original-sequence artifact/NN masks and NaN gaps. Successive differences require two originally adjacent accepted intervals; rejected/abnormal beats or intervals are never bridged. No normality inference, automatic artifact deletion or interpolation occurs.
- Added duration/coverage reporting with configurable **300 s** minimum, longest contiguous accepted span, minimum-count statuses and undefined values for insufficient data. Computable short-record values remain descriptive and flagged; no clinical conclusion is drawn from heartbeat windows.
- Documented formulas, units, discrete-energy sampling dependence, offline future-sample requirements, mask responsibilities, denominator convention and clinical limitations in README/STUDY_GUIDE and generated definition files.

### Commands and actual test results

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -u demo_features.py
```

First suite: **206 passed in 20.29 seconds**, exit code 0. Additional numerical checks found two new-module edge cases before completion:

- Exact decimal-valued constant segments (e.g. 0.1) could have tiny mean roundoff and falsely nonzero standardized skewness/kurtosis. Added an exact constant-sample check and two decimal regression cases; the next full run passed **208 tests in 10.00 seconds**.
- At 360 Hz, float subtraction could classify an exact 18-sample (50 ms) RR change as slightly greater than 50 ms. Added a **1e-9 ms** numerical tolerance plus an integer-grid regression case. This corrected pRR50 counts from 346 to **345/2276** for 118, and 1285 to **1282/1985** for 119. It does not change ECG values or represent physiological threshold tuning.

**Final result: 209 passed in 9.95 seconds, exit code 0**. This includes all **141** existing tests and **68** new cases. No automated test run failed; the extra numerical checks expanded regression coverage. The existing real-cache test ran without skipping.

New tests cover known numerical moments/energy, constants/zeros, missing fixed regions, known RR context, missing neighbours, one/zero peaks, configurable minimum context, feature-to-heartbeat identity, boundary-skipped context retention, plain arrays, empty schemas, single beats, malformed or misaligned segments, invalid fs/windows/peaks/samples, NaN rejection/preservation, division-by-zero prevention, feature schema/units, exact repeatability, RR/NN formulas, mask naming, rejection gaps, abnormal-beat endpoint masks, no eligible successive pairs, duration/fragmentation flags, malformed masks and strict >50 ms handling.

The demo was executed three times successfully as numerical checks were added. The final run regenerated all outputs with the corrected strict-threshold convention. Timings vary; morphology/temporal values were reproducible and independently checked.

### Actual extracted rows and variability values

Only original references **118/119, MLII** were used, each **650000 samples / 360 Hz / mV**. No repeated noisy variants were loaded as feature examples and no independent training dataset was created. The pipeline was raw → default fourth-order 0.5–40 Hz engine, notch disabled → fixed NeuroKit detection without additional cleaning → 200/400 ms segmentation → extraction.

| Reference | Detected peaks / feature rows | Original RR intervals | Boundary windows skipped | Missing feature cells |
| --- | ---: | ---: | ---: | ---: |
| 118 | 2278 | 2277 | 0 | 5 |
| 119 | 1987 | 1986 | 0 | 5 |
| Total | **4265** | **4263** | **0** | **10** |

The heartbeat table has **4265 rows × 31 columns**: 21 features + 10 metadata fields. All fixed regions fit; no amplitude/morphology feature was missing in these recordings. Per recording, missing temporal values are one previous RR, one next RR, two previous/next ratios and one previous-RR deviation. They are blank in CSV and were not filled with zero or other substitute values.

| Reference | Mean RR (ms) | Rate (bpm) | SDRR (ms) | RR RMSSD (ms) | pRR50 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 118 | 792.188796 | 75.739521 | 93.084706 | 113.484330 | 15.158172 |
| 119 | 908.413058 | 66.049249 | 256.572356 | 463.577719 | 64.584383 |

These are **unvalidated RR variability**, not true NN HRV or clinical risk conclusions. All detected intervals were retained; no artifact/ectopic rejection or NN assertion was made for the demo. SDNN and pNN50 remain missing in both recording summaries. The eligible successive-difference counts are **2276** and **1985**. pRR50 divides by that eligible-pair count, not total accepted intervals.

Both full recording durations are **1805.555556 s**; accepted detected-interval spans are **1803.813889 s** and **1804.108333 s**. The reporting-duration and contiguous-span flags are true, but do not establish stationarity, normality or clinical validity. Different variability values cannot be attributed to autonomic physiology from this experiment.

Final measured stage times (seconds), excluding plotting/output writing:

| Reference | Load | Filter | Detect | Segment | Features | Variability | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 118 | 0.031017 | 0.013118 | 0.049463 | 0.003944 | 0.264552 | 0.001527 | 0.363621 |
| 119 | 0.031786 | 0.013785 | 0.049456 | 0.004717 | 0.249632 | 0.000806 | 0.350182 |

These are actual single-run wall-clock observations, not repeated performance benchmarks or continuous real-time guarantees.

### Generated artifacts and independent verification

Under `results/features/`:

- `heartbeat_features.csv`: **4265** aligned feature rows.
- `recording_variability.csv` / `recording_variability.json`: **2** recording-level RR summaries; undefined NN fields blank/null.
- `feature_definitions.csv`: **31** column definitions with units and roles; `feature_schema.json`: ordered metadata/features and missing/future-sample conventions.
- `variability_definitions.csv`: **7** recording-measurement definitions with units, RR/NN naming and denominator conventions.
- `processing_times.csv`: **2** stage-timing rows.
- `metadata.json`: pipeline configuration, versions, missingness/QRS availability audit and **6** reference-file hashes.
- `temporal_distributions.png`, `morphology_distributions_1.png`, `morphology_distributions_2.png`: all 21 feature distributions.
- `rr_histograms.png`, `feature_correlations.png`, `heartbeat_118_MLII.png`, `heartbeat_119_MLII.png`: **7 PNGs total**.
- `feature_correlations.csv`, `correlation_pair_counts.csv`: **21×21** feature-only correlation/pair-count matrices.
- `verification.json`: successful independent checks performed in this session.

Verification reran the complete pipeline and independently recomputed **all 21 features for all 4265 rows**, comparing skewness/kurtosis with SciPy and verifying original peak/window alignment. It verified all **10** preserved missing cells, both recording variability rows, strict p50 counts directly from integer sample differences, recording CSV/JSON agreement, all **441** correlation cells and their pair counts, schema roles/units, timing sums, **6** cached-file hashes and decoding of all **7** PNGs. All checks passed; no raw ECG arrays were printed into AI context. The annotated 118 heartbeat, feature correlation heatmap and RR histograms were visually inspected. `git diff --check` passed with only standard LF/CRLF notices; source diffs confirmed that working Milestone 1–3 modules were unchanged.

### Limitations and pending work

- Only two underlying references and one lead each in this demo. Beats within a record are correlated; thousands of rows are not thousands of independent patients. Keep patient/reference groups together in future splits and do not add noisy derivatives as independent patients.
- Features inherit detector errors, ectopy, fixed-window overlap, lead polarity, filtration effects and baseline/units. A valid numerical window is not necessarily a clinically valid heartbeat.
- Next RR, ratios and future local context are offline quantities; default zero-phase processing and post-peak windows also require future samples. A causal pipeline would need a different feature/timing protocol.
- Fixed QRS-region energy is not clinical QRS duration or QRS delineation. Discrete energy depends on fs/window length; preserve provenance before any cross-acquisition comparisons.
- No intervals were validated normal in this demo. Caller-validated NN support is unit-tested, but clinical adjudication, artifact protocols and controlled-duration interpretation remain external responsibilities. No individual heartbeat window supplies clinical HRV conclusions.
- Missing values remain missing; constant-window skewness/kurtosis and zero-energy ratios are undefined. Future handling must be specified within leakage-safe training folds, not prefilled here.
- Pooled correlations can reflect algebraic feature dependence and between-record differences. They do not establish causation, feature importance or clinical predictive ability.
- Milestone 5 below adds labeled dataset preparation and training-only EDA. Independent model validation, classification, balancing and model training remain unimplemented. Dashboard and all Semester 2 techniques remain pending; heartbeat classification and future cardiovascular risk prediction remain distinct tasks.

## Milestone 5 — labeled dataset preparation and exploratory data analysis

Completed on **2026-11-30** with the existing **Python 3.14.4** environment. No filtration, detection, segmentation, feature-extraction or other working source module was rewritten. No new packages were installed, and no model was trained.

### Implementation and acquisition

- Added `src/dataset_builder.py`, `src/label_mapping.py`, `src/data_split.py`, `build_dataset.py`, `explore_dataset.py`, and the three requested test modules.
- Used WFDB to acquire the **138 missing files** for the other 46 original MIT-BIH records, reusing the six existing 118/119 files. All **48 original records / 144 waveform-header-annotation files** are cached under `data/mitdb/1.0.0/`. Network acquisition completed successfully through the permitted WFDB download execution.
- The earlier loader intentionally validates only paired records 118/119. Added a full-release acquisition/validation adapter using its versioned cache and the existing processing modules, rather than widening/replacing that working loader.
- Verified original recording IDs, 360 Hz, 650000 samples, required MLII channel by name, mV units, selected-channel decoded checksum/initial sample, expert annotation availability/fs and valid beat indices. Wrong/corrupted files are errors, not silent exclusions.
- **Excluded 102 and 104** for missing MLII. Correctly selected **channel index 1 for record 114**, whose lead order is reversed. All **46 eligible recordings / 45 patients** contributed supervised rows. No V1/V5 fallback, second-lead examples or NST derivatives were included.
- Reused the full-record default 0.5–40 Hz filter, fixed NeuroKit detector without second cleaning, default 200/400 ms segmentation and exactly **21 existing feature definitions**. No detector/filter/window settings were tuned on this cohort or the test partition.
- Added binary mapping **N → 0**, **L/R/B/A/a/J/S/V/r/F/e/j/n/E → 1**. Excluded paced `/`, paced fusion `f`, unknown `Q/?`, every standard non-beat marker and unrecognized codes. `label_mapping.json` gives complete included/excluded lists. This is a custom heartbeat mapping, not AAMI class aggregation, patient diagnosis or prospective risk labeling.
- Matched all standard beat symbols using the existing full-record chronological one-to-one **150 ms** rule before label exclusions. Only matched included symbols with complete feature windows enter supervision. Original annotation row index/sample/symbol and signed timing error remain metadata.
- Added dataset validation for exact schema, original-record/patient identities, one-to-one source/detection keys, annotation-label consistency, sampling frequency, matching-error arithmetic, numeric feature types and preservation of NaN. Data has **16 metadata columns + 21 features + 1 target = 38 columns**.
- Cached compressed derived tables/audits under ignored `data/dataset_cache/`, keyed by source/code hashes, dependency/Python versions and tolerance. Large required exported CSVs remain local and are ignored by Git; small manifests, coverage tables and plots are retained.

### Verified patients and split policy

The [official directory](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm) documents **48 recordings from 47 subjects** and the shared **201/202** subject. Together these establish the complete subject grouping, encoded in `RECORD_TO_PATIENT`. IDs are documented released-dataset pseudonymous group keys, not hospital identifiers or identities guessed from demographics. Unknown records have no assumed patient mapping.

Permuted sorted contributing patient keys with **seed 42**, reserving **ceil(45×0.2)=9** test patients. The first candidate satisfied the required presence of both binary classes in train/test; **candidate_attempt=1**. No feature statistics, class-ratio optimization, model scores or test performance selected the split. Both 201/202 belong to training, with **zero patient overlap**. No scaling, imputation, oversampling, feature selection or balancing occurred.

### Executed smoke test, full build and automated tests

```powershell
.\.venv\Scripts\python.exe build_dataset.py --smoke --offline
.\.venv\Scripts\python.exe build_dataset.py --offline
.\.venv\Scripts\python.exe explore_dataset.py
.\.venv\Scripts\python.exe -m pytest -q
```

The cached 118/119 smoke run succeeded first: **4264 supervised beats**, **1543 class 0 / 2721 class 1**, with one unmatched detection and one missed expert beat. The smoke is generation-only because only 119 supplies class N; a both-class patient-wise holdout is impossible from these two records. It did not create a leaking beat-wise substitute split. The later full build completed all holdout/EDA requirements.

Initial full tests: **273 passed in 10.65 s**. Added acquisition/schema safeguards and two tests for frequency/error provenance and exported split schema/missing values; the next full run had **275 passed in 10.03 s**. After improving EDA axis units, the **final full suite passed 275 tests in 10.29 s, exit code 0**: all **209** existing tests plus **66** new cases. No test run failed; the existing real-cache integration test ran without skipping.

New tests cover every included abnormal symbol, every documented excluded/non-beat code, unknown/invalid symbols, complete beat-policy partition, original annotation row/sample alignment, excluded beats competing before label exclusion, one-to-one matching and missing windows, duplicate source/detection keys, target/provenance corruption, metadata exclusion, offline cache reuse, invalid NST IDs, reversed/missing leads, intermediate caches and NaN preservation, verified subject mapping, shared 201/202 identity, patient separation, repeatable seed-42 splitting, feature-value/row-order independence of assignments, infeasible small splits, invalid fractions, output schema, feature allowlist and matching-error arithmetic.

The full build completed twice with identical recording/row/class counts and patient assignments. The final build recomputed every record with the final safeguards (**0 derived-cache hits**) and took **27.108204 s**. This is a single-run observation, not a performance guarantee. EDA was regenerated for the final exported split. No processing algorithm, cutoff, detector setting, matching tolerance or feature definition was changed in response to dataset/class/test results.

Executable acquisition command for another machine or network recovery:

```powershell
.\.venv\Scripts\python.exe build_dataset.py --download-only
```

Then run the build with `--offline`. `--no-cache` forces regeneration of derived tables.

### Actual dataset, balance and partitions

| Partition | Patients | Original records | Class 0: N | Class 1: selected abnormal | Total beats |
| --- | ---: | ---: | ---: | ---: | ---: |
| All eligible supervised data | 45 | 46 | 74585 | 25812 | **100397** |
| Training | 36 | 37 | 58357 | 18870 | **77227** |
| Testing | 9 | 9 | 16228 | 6942 | **23170** |

Overall composition is **74.290068% N / 25.709932% selected abnormal**, majority/minority ratio **2.889547:1**. Holdout is **80:20 patients**, approximately **76.92:23.08 beats** because patient beat counts differ. Both classes occur in both partitions; subtype representation is not guaranteed.

Test records: **106, 200, 203, 208, 212, 215, 219, 232, 234**. The other 37 eligible records are in training, including both 201 and 202. The complete mapping/assignments and file hashes are saved in `split_manifest.json`.

Retained annotation counts:

| Symbol | Count | Target |
| --- | ---: | ---: |
| N | 74585 | 0 |
| L | 7836 | 1 |
| R | 7255 | 1 |
| V | 6894 | 1 |
| A | 2443 | 1 |
| F | 799 | 1 |
| j | 229 | 1 |
| a | 149 | 1 |
| E | 106 | 1 |
| J | 83 | 1 |
| e | 16 | 1 |
| S | 2 | 1 |

Included symbols B/r/n were absent from the eligible annotation population; no examples were fabricated for them. All `/ f Q ?` supervised counts are zero by policy.

### Detection/retention coverage and negative findings

Across eligible records: **105020 detections**, **105078 expert beat annotations**, **104310 matched pairs**, **710 unmatched detections** and **768 unmatched expert beats**. Excluded-symbol matches total **3892** (3619 paced, 260 paced fusion, 13 unclassifiable). Another **21** included matches had incomplete boundary windows. Thus `104310−3892−21 = 100397` supervised rows.

| Annotation group | Expert count | Matched | Retained | Detection coverage | Retention coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Class 0 (N) | 74790 | 74602 | 74585 | 99.748629% | 99.725899% |
| Class 1 (selected abnormal) | 26393 | 25816 | 25812 | 97.813814% | 97.798659% |
| A | 2546 | 2443 | 2443 | 95.954438% | 95.954438% |
| L | 8075 | 7838 | 7836 | 97.065015% | 97.040248% |
| V | 7124 | 6894 | 6894 | 96.771477% | 96.771477% |

The abnormal population is less completely retained than N, exposing detector/segmentation selection bias. Excluded unknown/paced events and the two missing-MLII records further change the cohort. These counts describe selection, not classifier accuracy. Retention cannot measure a future classifier's behavior on missed beats or excluded event types. Full class/symbol coverage, including excluded symbols and non-beat annotation counts, is saved for review.

**175 missing feature cells** remain unfilled: **141 training / 34 testing**. Training missingness: previous RR **35**, next RR **18**, previous/next ratio **53**, previous-RR deviation **35**. No other training feature is missing in this run. The schema and candidate list are unchanged by missingness. Matching complete beats does not justify inventing missing temporal neighbours.

### Exploratory analysis and generated artifacts

Feature statistics, per-feature missingness, class-conditional feature distributions and correlations use **train.csv only** (77227 beats / 36 patients). Test reporting is limited to descriptive counts/labels/patients plus schema/source verification. No test-feature exploration, feature selection or model performance was used. Density histograms compare classes visually without altering data or class balance.

Generated under `results/dataset/`:

- Required **heartbeat_dataset.csv**, **train.csv**, **test.csv** (approximately 48.93 / 37.65 / 11.28 MiB); these regenerable large tables are ignored by Git.
- Required **feature_columns.json**, **label_mapping.json**, **split_manifest.json**, **dataset_summary.json**.
- `dataset_schema.json`, `feature_definitions.csv`, `recording_audit.json`, `source_manifest.json` (**144 original-file hashes**).
- `coverage_by_symbol.csv`, `coverage_by_class.csv`, `annotation_symbol_distribution.csv`, `class_distributions.csv`, `heartbeat_counts_per_patient.csv`.
- Required **feature_statistics.csv** (**21 training-only rows**), plus `feature_missing_values.csv`, `train_feature_correlations.csv` and `train_correlation_pair_counts.csv` (**21×21**).
- **9 EDA PNGs**: three training class-conditional feature distribution sheets, training correlation heatmap, training missingness, overall/train/test class counts, retained annotation-symbol counts, counts per patient and annotation-class coverage.
- `eda_manifest.json` binds training-only analysis to the split hashes; `verification.json` records the checks below.
- Generation-only smoke tables/manifests remain in `results/dataset/smoke/`; compressed intermediate per-record tables/audits remain under ignored `data/dataset_cache/`.

### Actual independent verification

Every **100397** supervised row was checked against original expert annotation index/sample/symbol and regenerated original-grid features. An independent sparse bipartite matcher confirmed maximal full-record matching cardinality for all **46** eligible records. Regenerated match/complete-window intersections exactly matched the exported supervised event keys and binary targets. No detected or expert annotation key is duplicated within a record.

The seed-42 patient split reconstructed **exactly**, including feature values and NaN locations, and both 201/202 were confirmed on the training side. Primary/train/test file hashes and all **144** source-file hashes matched. All **21** training feature-statistic rows, missing counts, **441** training correlation cells/pair counts and all **9** decoded plots passed verification. No raw ECG arrays or complete CSV contents were printed into AI context. The final class-count, temporal-feature distribution and annotation-coverage plots were visually inspected. Full-range temporal histograms retain long-RR outliers, which compress their central distributions; no clipping or artifact correction was applied. `git diff --check` passed with standard LF/CRLF notices, existing tracked source modules had no changes, and Git ignore checks confirmed the three large dataset exports and intermediate cache remain untracked.

### Limitations and pending tasks

- This is **heartbeat-level N-versus-selected-abnormal classification data**, not clinical diagnosis, normal-patient identification or prospective cardiovascular risk prediction. No classifier was trained or evaluated.
- Label coverage is conditional on the fixed detector and complete-window matching protocol. Abnormal under-retention, permitted 150 ms localization error and ambiguous event matching can bias/noise the labels.
- MLII availability, paced/unknown exclusions and the original arrhythmia-enriched sample restrict generality. Removing paced examples does not erase paced activity from neighbouring raw RR context or exclude entire paced recordings.
- Small subtype counts (e.g. S=2) and a single patient holdout limit later evaluation. Both binary classes are guaranteed per split, not all subtypes; class prevalence does not estimate population disease prevalence.
- Thousands of correlated beats are not independent patients. Keep all 201/202 and any future derivatives grouped, and fit future preprocessing/model choices inside patient-grouped training validation.
- Future RR/local context, post-peak windows and zero-phase processing make these offline features. They do not establish a causal or prospective prediction setting.
- Missing feature values remain missing. Training-only imputation/scaling and any balancing/selection require a later explicit workflow; none were applied here.
- Milestone 6 below completes baseline training and conditional classification evaluation. Dashboard and all Semester 2 explainability/agentic/RL/personalized-risk work remain pending.

## Milestone 6 — baseline machine learning classification and evaluation

Completed **2026-11-30** in the existing **Python 3.14.4** environment. Reused exported Milestone 5 tables; no full dataset regeneration, acquisition, filter/detector/segmentation/feature-engine changes or new dependency installation occurred. Recorded the already installed **scikit-learn 1.9.1 / Joblib 1.6.0** in requirements.txt.

### Implementation and experiment protocol

- Added `src/model_training.py`, `src/model_evaluation.py`, `train_models.py`, two requested test modules, `models/` and `results/ml/`.
- Verified the exact 21-feature allowlist/order, source split hashes, existing 38-column dataset schema, original patient identities, annotation-label consistency, unique detected/annotation keys, class counts and manifest memberships. Verified **zero train/test patient overlap**; both 201/202 remain in training. Rejected corrupt/duplicate inputs rather than silently changing the split.
- Predictive matrices contain only the 21 declared features. A persisted Pipeline schema guard rejects metadata, reordered/extra/missing/duplicate columns, strings and infinity. NaN is allowed and source missingness preserved (**141 train / 34 test**).
- Each Pipeline fits median imputation within the current CV fitting partition; Logistic Regression also fits StandardScaler there. RF has no scaler. `keep_empty_features=True` preserves entirely missing columns with the explicit zero fallback. Fold/final audits show **no entirely missing training feature** in this actual experiment.
- Fixed LR: C=1, lbfgs, max_iter=3000, random_state=42. Convergence warnings are errors. Fixed RF: **100 trees**, max_depth=16, min_samples_leaf=2, sqrt features, bootstrap=True, random_state=42, n_jobs=4. Each model family has unweighted/balanced variants. Majority DummyClassifier is a reference. No SMOTE, deep learning, feature selection, calibration or hyperparameter search was implemented.
- Full CV uses **five shuffled StratifiedGroupKFold folds, seed 42**. Validation patient counts **6,8,8,7,7**; fitting counts **30,28,28,29,29**. Every fitting/validation partition contains both classes, every validation row appears once and all fold patient overlaps are zero. No held-out patient enters CV.
- Select using arithmetic mean abnormal F1; balanced accuracy then AP resolve ties. Exclude the dummy from selection. Saved the decision before held-out predictions. **Unweighted Logistic Regression** was selected using training CV alone. Refit all five fixed configurations on the complete training set; evaluate on the unchanged held-out set at the classifier's default prediction rule. No test-based changes followed the scores.
- Implemented accuracy, balanced accuracy, precision, sensitivity, specificity, abnormal/macro F1, AUROC, AP, true-row/predicted-column confusion matrices and fit/inference times. Single-class patient balanced accuracy/AUROC/AP and absent-class rates are explicitly missing; undefined positive precision/F1 use zero by convention. Annotation rows report binary target recall, not multiclass subtype recognition.

### Actual executions, smoke corrections and tests

```powershell
.\.venv\Scripts\python.exe train_models.py --smoke
.\.venv\Scripts\python.exe train_models.py
.\.venv\Scripts\python.exe -m pytest -q
```

The initial **41 new tests passed in 4.79 s**. The first integration smoke exposed a training patient with fewer than 80 eligible beats; corrected the sample to `min(80, patient_rows)` without replacement and added a regression test. The next smoke exposed floating-point summation differences in parallel RF probabilities (maximum observed difference **2.22e-16**). Reload verification now requires exact predicted classes and probability absolute tolerance **1e-14**, with zero relative tolerance, rather than bitwise probability identity. No estimator parameters or dataset values were changed by those fixes.

The corrected training-only smoke succeeded **before full training**, using **2859 rows / 36 training patients**, three grouped folds and five-tree forests. It never evaluates held-out patients; its resubstitution scores are not generalization estimates. The final smoke was rerun successfully after output-metadata clarification. Smoke artifacts remain separate.

The full experiment executed once and finished successfully in **60.682078 s**, including CV, final fits, serialization verification, plotting and exports. Later verification only reloaded models/recomputed metrics; it did not refit or tune candidates. Explicit JSON confusion matrices and a clearer probability-tolerance metadata field were added from the saved counts without changing predictions.

Full suite after implementation: **317 passed in 13.00 s**. Final full suite after the metadata change: **317 passed in 12.66 s**, exit code 0: all **275 prior tests + 42 new tests**, no skips/failures. New tests cover known metric formulas, majority baseline, invalid/empty inputs, single-class undefined metrics, symbol alignment, schema enforcement, metadata exclusion, missing-value preservation, entirely missing fitting columns, training-only median/scaler statistics, immutable statistics on extreme evaluation values, grouped fold separation/reproducibility, infeasible folds, cloned-pipeline isolation, selection criteria, patient-size-safe smoke sampling, repeated fits, Joblib persistence, input hash/schema/membership/label corruption and duplicate handling.

### Actual training-only cross-validation results

Mean ± sample SD across five folds; these are not confidence intervals or independent patient estimates.

| Configuration | Abnormal F1 | Balanced accuracy | Average precision |
| --- | ---: | ---: | ---: |
| **Logistic unweighted: selected** | **0.576256 ± 0.134002** | **0.725489 ± 0.078826** | **0.665760 ± 0.096671** |
| Logistic balanced | 0.535178 ± 0.070408 | 0.707401 ± 0.052042 | 0.647388 ± 0.085246 |
| Forest unweighted | 0.484170 ± 0.124412 | 0.665205 ± 0.083369 | 0.514425 ± 0.039532 |
| Forest balanced | 0.482574 ± 0.122423 | 0.667884 ± 0.087579 | 0.528618 ± 0.075811 |
| Majority dummy | 0.000000 ± 0.000000 | 0.500000 ± 0.000000 | 0.244974 ± 0.021580 |

### Actual untouched holdout results

Training: **77227 beats / 36 patients**, 58357 N / 18870 abnormal. Testing: **23170 beats / 9 patients**, 16228 N / 6942 abnormal. Ordered feature count remains **21**. All metrics below use abnormal=1 and only eligible matched windows.

| Configuration | Accuracy | Balanced accuracy | Precision | Sensitivity | Specificity | F1 | Macro F1 | AUROC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic unweighted: selected** | **0.804014** | **0.739000** | **0.714107** | **0.576779** | **0.901220** | **0.638138** | **0.751877** | **0.869082** | **0.786450** |
| Logistic balanced | 0.757488 | 0.740158 | 0.579193 | 0.696917 | 0.783399 | 0.632625 | 0.725815 | 0.860918 | 0.787203 |
| Forest unweighted | 0.742857 | 0.660391 | 0.592342 | 0.454624 | 0.866157 | 0.514425 | 0.669775 | 0.811992 | 0.697702 |
| Forest balanced | 0.754812 | 0.698723 | 0.597045 | 0.558773 | 0.838674 | 0.577275 | 0.702303 | 0.841466 | 0.725302 |
| Majority dummy | 0.700388 | 0.500000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.411899 | 0.500000 | 0.299612 |

Selected confusion matrix: **[[14625,1603],[2938,4004]]**, rows true N/abnormal, columns predicted N/abnormal. The dummy's 70.04% accuracy already reflects test prevalence; accuracy alone is inadequate. Balanced LR improves sensitivity but lowers precision/specificity and F1. Better secondary held-out scores in another configuration did not replace the CV selection.

Single-run final fit / inference seconds (inference includes both predict and predict_proba, excludes ECG processing):

| Configuration | Fit seconds | Inference seconds |
| --- | ---: | ---: |
| Dummy | 0.108662 | 0.010798 |
| Logistic unweighted | 0.345180 | 0.016191 |
| Logistic balanced | 0.431520 | 0.014685 |
| Forest unweighted | 5.527552 | 0.115444 |
| Forest balanced | 5.181111 | 0.104500 |

These are single-run wall-clock observations, not continuous real-time or repeated performance guarantees.

### Patient/symbol failures and separate detection coverage

Selected-model patient results expose severe heterogeneity:

| Patient record | Eligible test beats | Abnormal beats | Abnormal F1 | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| 106 | 2026 | 519 | 0.983732 | 0.990366 | 0.992037 |
| 200 | 2596 | 857 | 0.970606 | 0.943991 | 0.999425 |
| 203 | 2814 | 307 | 0.307383 | 0.745928 | 0.619465 |
| 208 | 2943 | 1364 | 0.914919 | 0.847507 | 0.995567 |
| 212 | 2747 | 1825 | **0.010899** | **0.005479** | 1.000000 |
| 215 | 3357 | 165 | 0.850340 | 0.757576 | 0.998747 |
| 219 | 2154 | 72 | 0.182529 | 0.972222 | 0.699808 |
| 232 | 1780 | 1780 | 0.758717 | 0.611236 | undefined |
| 234 | 2753 | 53 | 0.107143 | **0.056604** | 1.000000 |

Patient 212 has **10/1825** abnormal beats correctly classified; 234 has **3/53**. Patient 232 contains no N, so its specificity/balanced accuracy/AUROC/AP are missing. Per-symbol correct binary classifications: N **14625/16228**, A **999/1422**, F **169/376**, R **104/2222**, V **2732/2867**, J **0/50**, S **0/2**, a **0/2**, j **0/1**. R recall **0.046805** and several zero-recall subtypes are explicit negative findings. Absent test symbols have no invented score. No test-driven corrective tuning occurred.

The copied detection coverage tables describe the **full eligible source cohort**, separately from classifier metrics: 105020 detections, 105078 expert beats, 104310 matched, 710 unmatched detections and 768 missed expert beats. Retained-window coverage is **74585/74790 = 99.7259% N** and **25812/26393 = 97.7987% selected abnormal**. These full-cohort denominators are not the test-only classification denominators and must not be multiplied into pooled classifier metrics as a claimed end-to-end result. The classifier excludes missed, paced/unknown, unmatched and incomplete-window events by the existing protocol.

### Generated artifacts and verification

Under `results/ml/`:

- Required `model_comparison.csv` (**5 configurations**), `cross_validation_results.csv` (**25 fold/configuration rows**), `test_predictions.csv` (**23170 rows**), `per_patient_metrics.csv` (**45 rows**), `per_annotation_metrics.csv` (**45 rows**), `evaluation_summary.json`, `feature_importance.csv` (**42 rows**).
- `cross_validation_summary.csv`, `cv_folds.json`, pre-evaluation `selection.json`, `logistic_coefficients.csv` (**42 rows**), separate `detection_coverage_by_class.csv` / `detection_coverage_by_symbol.csv`, and `verification.json`.
- **Seven PNGs**: confusion matrices, combined ROC/PR, model performance, CV performance, RF importance, LR coefficients and per-patient F1. Final confusion matrices and per-patient plots were visually inspected.

Under `models/`: five complete fitted pipelines, separate **selected_model.joblib**, documentation and **model_metadata.json**. Metadata includes the ordered features, exact parameters, software, split/model hashes, selection criterion, evaluation counts/results, confusion matrices and persistence verification. Software: Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, Joblib 1.6.0, Matplotlib 3.11.2. Joblib binaries and full row-level prediction exports are ignored by Git; small summaries/plots remain reviewable. The smoke has separate artifacts and model metadata.

Independent verification reloaded all **six** saved full-run pipelines and verified class predictions on **all 23170 test rows**, probabilities within `1e-14`, model hashes and exact input feature ordering. It independently checked medians against training data only and LR means/variances against imputed training data. It recomputed all **5 global**, **45 patient** and **45 symbol** metric rows using confusion counts, rank-based AUROC and threshold-based AP, reproduced CV folds and their 77227-row validation partition, verified CV means/SD and selected configuration, confirmed original missing cells, copied coverage tables, coefficient/importance schemas and decoded all **7 PNGs**. All checks passed. Source split hashes remain unchanged. `git diff --check` passed with standard LF/CRLF notices; no pre-existing tracked source module changed.

### Limitations and pending work

- This is **offline binary heartbeat classification**, not clinical diagnosis or future cardiovascular disease risk prediction. An N label is not a healthy-patient assertion.
- Conditional matched-window metrics cannot establish end-to-end all-beat classification; detector-dependent under-retention of abnormal events, MLII exclusions and paced/unknown exclusions remain selection biases.
- Only 36 training and 9 held-out patients; correlated beats, subtype scarcity, different morphology and severe patient/subtype failures limit generalization. Fold SD is not a confidence interval. No external validation or population prevalence claim is made.
- Future RR, complete post-peak windows and zero-phase filtering retain offline future dependence. No causal streaming evaluation was performed.
- Weighted models are not necessarily better or probability-calibrated. Feature importance and coefficients do not establish causality or clinical significance; correlated predictors complicate interpretation.
- The same single holdout must not become an iterative tuning set. Future model-design changes require an explicit training-only validation protocol and fresh independent evaluation.
- Milestone 7 below integrates the Streamlit dashboard. SHAP, deep learning, SMOTE, agentic AI, reinforcement learning and personalized prospective risk work remain unimplemented.

## Milestone 7 — integrated Streamlit ECG research dashboard

Completed **2026-11-30**, using the existing **Python 3.14.4** environment and already installed **Streamlit 1.67.0**. Read AGENTS.md and the completed Milestone 6 log first. Applied the local developing-with-streamlit skill and its installed version-matched dashboard, theme, performance, charts, design and testing references. No package installation, saved-model retraining or complete dataset regeneration was performed.

### Implemented interface and architecture

- Added **app.py**, **src/inference.py**, **tests/test_inference.py**, **tests/test_app.py**, **.streamlit/config.toml**, and **results/dashboard/verification.json**. Recorded the installed Streamlit version in requirements.txt. Existing working source engines are unchanged.
- Exact app title: **CardioAI — ECG Intelligence Research Platform**. Native Streamlit responsive cards, readable typography, teal/slate scientific theme, bounded tables and interactive Vega/Altair charts; no custom CSS or remote data service.
- Five workspaces: **Project Overview**, **ECG Signal Analysis**, **Heartbeat Classification**, **Experimental Results**, and **Research Limitations and Future Scope**. Every page has a prominent offline research-prototype disclaimer.
- The implemented overview shows acquisition → filtration → R-peak detection → segmentation → 21 features → machine learning → evaluation. Adaptive preprocessing, explainable AI, agentic orchestration, personalized prospective cardiovascular risk and reinforcement learning are explicitly separate proposed modules, not implemented capabilities.
- Cached original MIT-BIH selection reuses the full-release integrity-checked reader without downloading. It verifies original record IDs/headers/annotations, selects MLII by name, uses 360 Hz/mV and refuses records 102/104. Record 114's MLII channel ordering is covered by a new test.
- CSV supports explicit column/header selection, initial-row skipping, configurable uniform sampling frequency, lead, units and metadata confirmation. Shows sample count/duration. Missing, nonnumeric, infinite, empty or malformed input is rejected without silently dropping/interpolating rows. Interactive limits: **20 MiB / 2000000 samples**. CSV provenance is user-declared and external-device performance remains unvalidated.
- Reuses full-record ECGFilterEngine, optional 50/60 Hz notch, quality flags/ADC clipping when limits are supplied, NeuroKit detection with second cleaning disabled, aligned default 200/400 ms segmentation, original feature extraction and unvalidated recording-level RR variability. Full-record Welch PSD and all original sample indices are retained.
- Signal view shows raw/filtered ECG with peaks, selectable time interval, PSD, engineering quality flags, RR histogram/statistics, individual heartbeat segments and feature rows. Display slicing/subsampling never reprocesses the full recording. Input edits apply on a new Analyze ECG action; source and previous processing time identify the last completed analysis.
- Classification loads the trusted selected full-run unweighted LR Pipeline after checking metadata, model SHA-256, 21-feature ordering and software versions. Only declared features enter prediction; the original imputer/scaler/classifier is never fitted on input data. Shows classes, abnormal scores, feature inspection, class distribution and detected/segmented/classified/unclassified counts.
- Requires raw MLII, **360 Hz**, **mV**, original **0.5–40 Hz filter**, **notch off**, default **200/400 ms segmentation** and the unchanged feature defaults. Unconfirmed/incompatible sources, fewer than two peaks or no complete windows block scoring while analysis remains usable. No resampling, lead/unit conversion or polarity inference is attempted. DC power does not eliminate environmental mains interference; notch remains available for analysis but blocks this model's scoring.
- Retrospective annotation eligibility is not falsely inferred for new inputs: inference scores complete detected windows without expert gating. Paced, unknown or unmatched detections cannot automatically be removed, and this population differs from the matched eligible test cohort. Boundary/compatibility/pending reasons remain explicit.

### Saved results and negative findings

Result panels load existing CSV/JSON/PNG artifacts, not hardcoded metrics or regenerated experiments. They show synthetic reference filtration metrics, real-record filter comparisons/noisy and noise-free conditions, raw/filtered peak matching, dataset/class/patient counts, patient-separated split, model/CV comparison, confusion matrices, ROC/PR curves and patient/symbol tables. Missing artifacts produce warnings without crashing unrelated panels.

The page calculates and prominently displays the existing negative results:

- **9/24** noisy cases have SNR degradation for **each order 2/4/6**.
- **14/24** noisy cases have R-peak F1 degradation after filtering.
- Selected-model patient **212 sensitivity = 0.55%**.
- Selected-model **R-symbol binary target recall = 4.68%**.
- Abnormal retention **97.7987%**, below N retention **99.7259%** in the eligible source cohort.

These are distinct experimental denominators. The dashboard preserves the existing **100397** labeled rows, **21** predictors, **36/9** disjoint train/test patients, selected LR and saved CV/holdout metrics. No metric-driven tuning or future-risk interpretation occurs.

### Privacy, caching and reliability

Uploaded ECG, features and predictions remain in per-session memory, never on disk or in global data caches. No patient-data external API, cloud inference or upload service is used. Configuration binds **127.0.0.1** and disables usage telemetry. Clear session analysis removes completed arrays/predictions; the uploader's remove control discards its own file buffer. This local prototype does not implement multi-user clinical hosting or authentication.

Only public cached MIT-BIH analyses use bounded `st.cache_data(max_entries=2)`; small saved result tables use a separate bounded cache. Models use `st.cache_resource(max_entries=1)`. File timestamps/sizes key cache invalidation. Work happens on Analyze/Classify actions, and view changes reuse the completed results. Missing models/cache files/results, malformed CSV, short/flat signals, insufficient peaks and incompatible notch/acquisition settings have visible messages rather than diagnostic substitutes.

### Actual tests and runtime verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_inference.py tests/test_app.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The initial **44 new tests passed in 27.80 s**. Added three tests for model hash/software integrity, missing-result panels and a missing-model inference error. The first complete suite passed **364 tests in 55.19 s**. After adding a quality warning on the classification page and a readable architecture caption, the **final full suite passed 364 tests in 52.72 s, exit code 0**: all **317 prior tests + 47 new tests**, no skips/failures. No automated test run failed.

Coverage includes exact saved-Pipeline prediction equality, feature order/metadata exclusion, original-grid alignment and input preservation, no second preprocessing, compatible/incompatible lead/fs/units/provenance/window/notch settings, CSV header/column/skip-row parsing, missing/invalid samples, invalid fs, short/flat/one-peak input, display slicing without processing, missing/corrupt artifacts, original MLII selection, all five workspaces and all five experiment panels, actual negative-finding text, interval reruns, prediction controls and session clearing.

The AppTest uploader does not exercise a real browser file chooser; CSV parsing/selection/validation is covered by pure tests, while the no-file upload flow is smoke-tested in the UI. No private patient CSV was used for verification.

Started an isolated headless local server on **127.0.0.1:8765**, with the temporary agent API enabled only through CLI. Health returned **ok**. Read its generated OpenAPI schema, then completed **8 initial + 3 final live interactions**, including cached analysis, interval changes, classification, saved-model results and limitations. Every response was **ready**, with **zero runtime exceptions**; the server console had no application warnings/tracebacks. It is stopped after verification; the normal launch command above uses port 8501 without enabling the agent API.

Desktop **1440 px** and mobile **430 px** Chrome previews were rendered and visually inspected. The mobile body width was **430 px**, matching the viewport with no horizontal overflow. An initial screenshot was captured before the mobile page finished loading; a subsequent browser check explicitly waited for the saved-result cards before capturing the verified mobile preview. Public-data screenshots and temporary browser/runtime files stay under ignored `data/`.

For independent inference verification, reran only the original pipeline on cached held-out record **106**, not the full cohort. It yielded **2040 detected / 2040 complete / 2040 classified** windows. All **2026** retrospectively eligible rows in the saved Milestone 6 prediction export were present and their predicted classes matched **exactly**, with score absolute error <= **1e-14**. The extra 14 detections are not claimed eligible or correctly classified; inference does not have the retrospective annotation gate.

Verified all **six** saved full-run model hashes and both original train/test CSV hashes are unchanged. No pre-existing tracked source engine changed. Python compilation and `git diff --check` passed, with only standard LF/CRLF notices. Optional static type checking was unavailable: neither ty nor mypy is installed, and ty was absent from the offline tool cache. No type-check success is claimed; execution tests and live checks passed.

Small reproducible audit summary: **results/dashboard/verification.json**. Main execution documentation and mathematical/provenance explanation were added to README.md and STUDY_GUIDE.md.

### Limitations and remaining scope

- Offline research prototype, not medical diagnosis, treatment guidance, continuous monitoring or prospective cardiovascular disease prediction. Scores are uncalibrated selected-abnormal heartbeat outputs, not future-risk probabilities.
- CSV acquisition metadata is user-confirmed rather than independently verified. Different sensors, lead morphology, calibration, artifacts and recording protocols require external validation.
- Classifier testing is conditional on eligible matched windows; new-record scoring cannot automatically exclude unknown/paced/unmatched events. Detection coverage remains a separate measurement.
- Severe patient/subtype failures, lower abnormal retention, only nine held-out patients, correlated beats and arrhythmia enrichment remain unchanged. The interface does not improve or clinically validate the model.
- Display subsampling can hide details in very long views; use short intervals to inspect morphology. Quality/short-duration RR flags are descriptive, not clinical certification or true NN HRV.
- Multi-user production security, hardware integration, authentication and clinical data governance are outside this local milestone.
- Adaptive preprocessing, SHAP/explainable AI, agentic AI, reinforcement learning and personalized prospective risk remain proposed and unimplemented.

## Milestone 8 · Semester VIII external ECG validation and failure analysis

Verified on **2026-12-04** in the existing Python **3.14.4** environment. The external evaluator and internal failure audit are implemented and tested. **The primary external evaluation is blocked.** No external patient, record or eligible beat reached scoring. The closest 360 Hz release, MIT-BIH ST Change v1.0.0, lacked defensible verification of raw MLII placement, patient grouping and independence from MIT-BIH Arrhythmia. Other reviewed sources also failed frozen acquisition, annotation or provenance requirements. External performance and uncertainty remain unmeasured. [Cohort eligibility](results/external_validation/cohort_eligibility.csv) · [Primary run status](results/external_validation/external-blocked/status.json)

The frozen evaluator admits versioned, local WFDB inputs after score-blind evidence review. It checks identity, calibrated acquisition, annotation coordinates and patient linkage, then applies the existing full-record processing and fitted model. It accounts for all declared beat events using the original 150 ms matcher, preserves unscored outcomes, reports conditional and end-to-end denominators separately, and supports fixed-seed patient-cluster bootstrap intervals. The protocol was recorded before scoring fixtures and the original 212 replay. Loader development used deterministic fixtures. [Protocol](results/external_validation/protocol_v1.json)

### Actual runs

```powershell
.\.venv\Scripts\python.exe validate_external.py --smoke --name milestone8
.\.venv\Scripts\python.exe validate_external.py --name blocked
.\.venv\Scripts\python.exe audit_failures.py --name milestone8
.\.venv\Scripts\python.exe -m pytest -q
git diff --check
```

- **Fixture workflow** exited 0 in 1.256 s inside the command. Three synthetic records across two fixture patient groups contributed 27 expert events, 18 detections and matches, nine unmatched expert events, two excluded matched beats and 16 scored matched eligible windows. The flat record remains in the denominator, with zero detections and undefined conditional endpoints. [Fixture run](results/external_validation/fixture-milestone8/status.json)
- **Primary eligibility command** returned Python exit 2 in 0.018 s. It wrote a blocker and zero attempted or included records. Its status confirms that it emitted no performance table. [Blocked run](results/external_validation/external-blocked/status.json)
- **Internal failure audit** exited 0 in 2.483 s. Saved evidence reproduced a patient-grouped CV abnormal F1 of **0.576256 ± 0.134002** and held-out abnormal sensitivity of **4,004/6,942 (57.68%)** for the selected unweighted Logistic Regression. Patient 212 had **10/1,825** correctly predicted abnormal beats and **1,815 false negatives**. Pooled R recall was **104/2,222** with **2,118 false negatives**. The overlap was **1,815 false negatives**, or **85.69%** of pooled R errors. All mapped R beats reached scoring. The single-record replay matched all 2,747 saved predictions and found zero missed expert beats, zero unmatched detections and one incomplete window with an N label. [Audit results](results/external_validation/audit-milestone8/audit.json) · [Findings and limitations](results/external_validation/FINDINGS.md)
- **Current full suite** passed **397 tests in 35.09 s**, exit 0, with 33 cases added since the previous dashboard run of **364 in 52.72 s**. An early focused run found one incorrect test assertion for the serialized bootstrap interval shape. The assertion was corrected and the final suite passed. The new tests cover source validation, semantic mapping, stage accounting, no-peak and feature-rejection cases, grouped uncertainty, frozen inference without fitting, and blocked or missing required input.
- **Integrity and output checks** confirmed all **471** original hashes across the model, split files, caches, benchmark artifacts, dashboard and existing processing modules. Fixture and audit exports reconciled against their source rows. Four plots decoded and were inspected for readability. Git diff whitespace checks passed. [Verification](results/external_validation/verification.json)

The remaining dependency is access to independently sourced recordings that document the frozen signal domain, expert beat annotation semantics and patient grouping. Adaptive preprocessing, SHAP, agent orchestration, reinforcement learning and future risk prediction remain future work.

## Milestone 9 · Integrated offline Semester VIII research demo

Implemented the waveform CNN comparison, local waveform occlusion explanation, bounded ECG tool orchestration and offline NST filter-policy replay. The separate `research_demo.py` workspace uses cached MIT-BIH input. Sensor input remains the final integration milestone.

- The CPU CNN smoke run and full five-fold patient-grouped run completed. Training-CV mean abnormal F1 was 0.7886 for the CNN and 0.5763 for Logistic Regression. The comparison uses the original partition and 23,170 scored eligible windows for the historical holdout.
- Held-out CNN accuracy was 80.52%, sensitivity 65.38%, specificity 87.00%, F1 0.6679 and AUROC 0.8964. Logistic Regression reached 80.40%, 57.68%, 90.12%, 0.6381 and 0.8691 respectively. CNN average precision fell from 0.7864 to 0.7798. The CNN recovered 535 additional abnormal windows and incurred 507 additional false positives.
- Q-learning RMSE was 1.6545 and 1.8413 mV across the two source-disjoint replay directions. Fixed order 2 had lower RMSE in both (1.6252 and 1.8137 mV). The learned policy is an experiment and is not applied by the classifier or dashboard agent.
- Verification: 400 pytest tests passed in 25.47 s using a fresh scratch base directory. The local Streamlit server health and two live interactions passed with the trained checkpoint. Original held-out records remain previously studied data. Independent external validation and prospective cardiovascular risk prediction remain unmeasured.
- Historical subgroup comparison: CNN sensitivity was 1,634/1,825 (89.53%) for patient 212 and 1,634/2,222 (73.54%) for R beats. These subgroups motivated the follow-up, so the figures are descriptive and require independent confirmation.

## Milestone 10 ? Experimental signal-adaptive filtering

Implemented record-level Welch rules and compared them with the existing fixed filter. On 12 MLII NST conditions from records 118 and 119, waveform RMSE improved in 4 and tied in 8. Beat-detection F1 improved in 2, worsened in 1 and tied in 9. Mean RMSE changed from 1.51765 to 1.48099 mV. Mean per-case F1 changed from 0.81112 to 0.81129. Across five synthetic cases, waveform error improved in 2, worsened in 1 (drift only) and tied in 2, with detection F1 1.0 in all cases. The optional notch reduced 50-Hz synthetic waveform error. Existing classifiers and live sensor acquisition were outside this experiment. Independent cohort and downstream classifier compatibility remain to be measured.
Verification: 402 pytest tests passed in 26.96 seconds. The paired NST detection regression was record 119 at nominal 0 dB (F1 0.67691 to 0.67561). The initial drift test exposed an invalid assumption of improvement, which was removed without tuning the filter.

## Milestone 11 ? Adaptive filter and frozen waveform CNN

The fixed branch reproduced the original holdout confusion counts and matched the 23,170 scored expert/window keys in the exported split. The adaptive policy selected the default filter for all nine original records. Both branches recorded conditional sensitivity of 4,539/6,942 (65.38%), end-to-end capture of 4,539/7,090 (64.02%), and 2,110 matched normal false positives. There were 148 unmatched eligible abnormal beats.

The secondary historical drift replay triggered a filter change for all nine records. Conditional sensitivity changed from 4,538/6,942 (65.37%) to 4,616/6,945 (66.47%). End-to-end capture changed from 4,538/7,090 (64.01%) to 4,616/7,090 (65.11%). Matched normal false positives increased from 2,112 to 2,123. Unmatched positive detections went from 23 to 21. The study supports keeping fixed filtering in the demo and further investigating drift-specific benefits. The full suite passed 404 tests in 30.63 seconds. Results do not establish external or sensor performance.

## Milestones 12?13 ? Longitudinal target and cohort feasibility

Locked the ARIC Visit 5, day-365 adjudicated definite/probable ADHF hospitalization endpoint before accessing any participant outcome rows. Implemented a local cohort audit with SHA-256 and schema checks, one baseline per patient, temporal availability checks, and separate states for early censoring, competing death, uncertain chronology and baseline exclusions. The normalized real-data path is local and requires a documented source/review manifest.

- Fictional smoke audit: 12 patient timelines. It found 2 events and 2 full event-free horizons, and separately counted competing death, censoring, unresolved states and exclusions.
- Actual public MIMIC demo metadata: 100 clinical patients and 275 admission rows. All 92 subjects represented by 659 ECG inventory rows linked to a clinical subject. No raw waveform or outcome label was obtained by this probe.
- Primary real ARIC cohort: blocked pending approved access and release-specific mapping of Visit 5, admission, death, surveillance and optional ECG availability. Counts are unknown. Model fitting remains for Milestone 14 after the actual audit.
- Verification: **421 tests passed in 25.64 s**. The fictional workflow exited 0, the no-bundle command returned the intended 2, and the public metadata probe exited 0. [Protocol](results/longitudinal/protocol.json) ? [Feasibility report](results/longitudinal/COHORT_FEASIBILITY.md)

## Milestone 14 · Clinical ADHF competing-risk baseline

On **2026-12-05**, implemented the fixed 365-day baseline for the locked Visit 5 endpoint. The estimator uses training-only preprocessing for the seven clinical predictors, separate exposure-weighted ADHF and death rates, and a development Aalen–Johansen constant comparator. It verifies the reviewed site design and freezes the patient split before fitting. The whole-site holdout reports censoring-weighted AUROC and Brier score, incidence-based calibration, and paired patient bootstrap intervals. Prespecified support floors block infeasible runs. [Analysis plan](results/longitudinal/risk_baseline/analysis_plan.json)

| Verification | Actual result |
| --- | --- |
| Fictional end-to-end run | Exit 0 in 4.49 s inside the command. Audited 1,080 invented timelines and modeled 712 development and 356 held-out patients. The held-out set contained 81 ADHF events, 44 competing deaths, 52 early censorings and 179 fully observed event-free horizons. |
| Fictional scores | AUROC 0.6199 and Brier 0.1802 for the clinical model. The training-incidence constant scored 0.5000 and 0.1868 respectively. All 300 requested bootstrap replicates were valid for the displayed endpoints. These estimates describe the fictional generator. |
| Approved ARIC run | Exit 2. An approved, reviewed Visit 5 data bundle and site design are required. The status records zero model fits and no primary metrics. |
| Tests and output checks | **438 passed in 59.07 s**, including 17 cases for the new baseline. Independently reconciled site partitions, holdout statuses, AUC, Brier score and checkpoint parity. Verified hashes for the fixture, split and fitted checkpoint. `git diff --check` passed. |

```powershell
.\.venv\Scripts\python.exe train_longitudinal_risk.py --smoke --name milestone14
.\.venv\Scripts\python.exe train_longitudinal_risk.py --name missing-source
.\.venv\Scripts\python.exe -m pytest -q --basetemp data/risk_baseline_pytest
```

Remaining work is source approval, release-specific normalization and site review, followed by the prespecified real run if event and follow-up support suffice. ECG augmentation depends on a verified same-patient baseline ECG and the real clinical comparator. [Fictional metrics](results/longitudinal/risk_baseline/fixtures/milestone14/metrics.json) · [Primary status](results/longitudinal/risk_baseline/blocked/missing-source/status.json) · [Verification](results/longitudinal/risk_baseline/verification.json)

## Milestone 15 · Incremental value of baseline ECG

On **2026-12-05**, implemented the paired, site-held-out comparison for the locked ADHF outcome. The workflow verifies the completed clinical run, patient/site manifest, outcome keys, checkpoint hash and saved predictions before accepting the ECG export. Source-reviewed, pre-index resting standard 12-lead reports supply ventricular rate, PR, QRS and raw QT. Both models refit on identical patients with usable ECG. The full-population comparison uses the exact original Milestone 14 clinical prediction wherever timely usable ECG is unavailable. [Frozen analysis plan](results/longitudinal/ecg_augmentation/analysis_plan.json)

| Verification | Actual result |
| --- | --- |
| Fictional workflow | Exit 0 in 7.12 s inside the command. Usable ECG in **507/712** development and **254/356** held-out timelines. The remaining **102** held-out predictions matched the frozen clinical fallback. |
| Paired fictional comparison | AUROC 0.6263 clinical and 0.6130 augmented. Brier 0.1768 clinical and 0.1786 augmented. The augmented-minus-clinical 95% bootstrap intervals were −0.0334 to 0.0085 for AUROC and −0.0015 to 0.0054 for Brier. |
| Full fictional comparison | The ECG-routed versus clinical-routed difference was −0.0100 AUROC and +0.0013 Brier. Both interval estimates used all 300 replicates. These comparisons verify the workflow on invented inputs. |
| Real run | Exit 2. A reviewed ARIC Visit 5 bundle, a completed matching real clinical baseline and a verified export of measurements available by index are required. Real coverage and incremental performance remain unmeasured. |
| Tests and reconciliation | **452 passed in 75.82 s**, including 14 new cases. Independently checked the saved patient counts, baseline predictions, fallback routing, AUC, Brier, calibration bin support and hashes. |

```powershell
.\.venv\Scripts\python.exe train_ecg_augmentation.py --smoke --clinical-run milestone14 --name milestone15
.\.venv\Scripts\python.exe train_ecg_augmentation.py --name missing-source
.\.venv\Scripts\python.exe -m pytest -q --basetemp data/ecg_augmentation_pytest
```

The public study documentation describes on-site automated reports and later central coding. The exact fields, timing and use permissions in the delivered release remain unresolved. Available ECG may select a different outcome mix across sites. The paired and full-population reports use separate denominators and share the original outcome definition. [ARIC field procedures](https://aric.cscc.unc.edu/aric9/sites/default/files/public/visitdocuments/v5/Manual%202%20Home%20and%20Field%20Center%20Procedures.pdf#page=47) · [Fictional metrics](results/longitudinal/ecg_augmentation/fixtures/milestone15/metrics.json) · [Primary status](results/longitudinal/ecg_augmentation/blocked/missing-source/status.json) · [Verification](results/longitudinal/ecg_augmentation/verification.json)

## Public-data pathway ? Real NHEFS clinical risk baseline

On **2026-12-05**, implemented official CDC download/cache, fixed-width record linkage, timeline auditing and historical temporal evaluation. The public source contained 14,407 participants. The cohort audit found 5,186 baseline-eligible participants. The final run used 2,571 for development and 2,614 for evaluation, excluding one evaluation timeline with unresolved event/death ordering.

The first-wave-only analysis reached 2 development events at 365 days and 28 at 1,825 days against a floor of 50. Its exploratory 3,650-day holdout contained zero participants observed event-free for the full horizon. Before fitting, the study documented an amendment to use consecutive completed interviews across applicable waves. Because held-out follow-up feasibility informed that change, the final result is exploratory.

At 3,650 days, 80 development admissions and 72 held-out admissions met the endpoint. Held-out time-dependent AUROC was **0.8463** (95% bootstrap interval **0.8075?0.8812**). Brier score was **0.02659** versus **0.02714** for a constant model. In the highest score group, mean prediction was **4.48%** against **11.66%** observed cumulative incidence. The checkpoint reproduced all evaluation predictions after reload, and **457 tests passed in 38.52 s**. [Findings, commands and limitations](results/longitudinal/nhefs/FINDINGS.md) ? [Cohort audit](results/longitudinal/nhefs/cohort_audit.json)

The clinical inputs are historical and the endpoint is coded HF-related hospitalization. Contemporary validation and a linked ECG comparison remain pending. The ARIC implementation still requires an approved bundle.

## Semester VIII roadmap after the NHEFS baseline

| Milestone | Work | Evidence needed to close it |
| --- | --- | --- |
| 16. Audit and recalibrate 10-year HF hospitalization risk | Freeze the baseline, fit one probability correction using only cross-fitted development predictions, and report the paired comparison on the historical temporal holdout. | Reproduce the original metrics, measure calibration and Brier score, and report uncertainty and any deterioration. |
| 17. Test whether baseline ECG adds value | Audit coverage of pre-index ECG linked to future outcomes for the same participants. Compare clinical-only and clinical-plus-ECG on the same eligible people if coverage and event support permit. | Verified same-patient linkage, comparable input measurements and a paired estimate with uncertainty. Record a feasibility result if those inputs are unavailable. |
| 18. Evaluate transfer to an independent cohort | Seek a more contemporary dataset with compatible predictors, endpoint and follow-up, then assess frozen models. | Eligibility and source audit, discrimination, calibration, outcome counts and subgroup uncertainty. Any subsequent update needs separate evaluation. |
| 19. Explain individual model outputs and add research workflow orchestration | Explain how inputs affected estimates and let the agent flag missing inputs, incompatible data and uncertain results. | Explanation and input-handling tests, traceable decisions and an offline demo with explicit limits. |
| 20. Evaluate an offline adaptive policy and finish the offline demo | Define a sequential signal-quality or measurement-acquisition task. Compare a rule-based policy with RL if suitable actions and rewards are available, or use a clearly labelled simulator. | Reproducible baselines and reward checks, with outcome claims restricted to the available evidence. |
| 21. Integrate the raw ECG sensor after the offline demo | Verify lead, sampling, gain and noise, then compare fixed and signal-adaptive preprocessing on recorded or replayed signals. | Signal compatibility and replay tests, with the original validated offline pathway available for comparison. |

## Milestone 16 - Development-only NHEFS recalibration

Completed on **2026-12-05** using the existing CDC cache. Five stratified development folds supplied 2,571 out-of-fold predictions and 80 events to fit one censoring-weighted logistic mapping. Evaluation used the original 2,614 later-exam patients, including 72 qualifying admissions. The run reproduced the frozen baseline metrics and verified exact prediction parity after reloading the mapping.

| Held-out result | Original | Recalibrated |
| --- | ---: | ---: |
| Time-dependent IPCW AUROC | 0.8463 | 0.8463 |
| IPCW Brier score | 0.02659 | 0.02599 |
| Highest-group mean prediction, 11.66% observed | 4.48% | 7.72% |
| Overall mean prediction, 2.79% observed | 2.83% | 2.32% |

The paired Brier change was **-0.000604**, with a 95% bootstrap interval of **-0.000994 to -0.000275** from 300 valid resamples. Overall calibration worsened, and the highest group still underestimated observed risk. The comparison reused a previously examined historical holdout. The adjusted estimates remain exploratory and independent validation is pending.

**463 tests passed in 86.17 s**, including six new tests. Counts, checksums, paired bins, metric arithmetic and the chart were verified. [Analysis plan](results/longitudinal/nhefs/recalibration/analysis_plan.json) | [Metrics](results/longitudinal/nhefs/recalibration/metrics.json) | [Calibration plot](results/longitudinal/nhefs/recalibration/calibration.png)

## Milestone 17 - Baseline ECG feasibility

Started on **2026-12-05** with an aggregate audit of the public NHANES I ECG measurements linked to the existing NHEFS cohort. The endpoint remains first documented HF-related hospitalization within **3,650 days**, with death as a competing event. The audit verified the original clinical source hashes and outcome counts, then checked ECG patient IDs, exam dates, lead counts and required measurements using the original temporal split. [Analysis plan](results/longitudinal/nhefs/ecg_augmentation/analysis_plan.json) | [Aggregate audit](results/longitudinal/nhefs/ecg_augmentation/cohort_audit.json)

| Outcome and coverage | Development | Evaluation |
| --- | ---: | ---: |
| Usable archived ECG / analyzable outcomes | 1,704 / 2,571 (66.3%) | 2,007 / 2,614 (76.8%) |
| HF admissions among participants with usable ECG | 51 | 50 |
| Competing deaths / right censorings among participants with usable ECG | 194 / 12 | 135 / 100 |
| Missing QT among participants with usable ECG | 57 | 30 |

Both partitions met the retrospective event and follow-up floors. The public release contains ECG measurements derived after the baseline exam. An exam-day comparison is blocked pending evidence that the structured predictors were available by index. A separate retrospective analysis would need a prespecified protocol for using measurements derived from archived baseline tracings. No paired models were fitted and incremental predictive value remains unmeasured. [Source timing and coverage](results/longitudinal/nhefs/FINDINGS.md#milestone-17-baseline-ecg-feasibility)

The real-data audit exited 0 in Python **3.14.4**. A separate fixed-width check reproduced the linkage, outcome and missing-QT counts and verified saved source hashes. **All 469 tests passed in 117.69 s**, including six new cases for the ECG audit. The focused ECG and NHEFS suite passed **11 tests in 7.20 s**. `git diff --check` passed.

```powershell
.\.venv\Scripts\python.exe audit_nhefs_ecg.py --download
.\.venv\Scripts\python.exe -m pytest -q --basetemp data/milestone17_pytest
```

## Milestone 18 - Independent validation of NHEFS risk

Started on **2026-12-05**. Selected **ARIC Visit 4 (1996–1998)** as the first independently recruited candidate for transfer of the frozen clinical model. The protocol uses the original 3,650-day coded HF hospitalization target, with death as a competing event. It requires the underlying inpatient records with an admission date and ordered discharge codes, compatible baseline measurements, and documented hospital surveillance. Published ARIC documentation supports the source review. Release-level compatibility and cross-study participant membership remain unverified. [Source review and input contract](results/longitudinal/nhefs/independent_validation/FINDINGS.md) | [Analysis plan](results/longitudinal/nhefs/independent_validation/analysis_plan.json)

The evaluator checks the frozen checkpoint, probability mapping and original development bin boundaries before applying both alternatives to identical patients. The report includes cohort counts, predictor missingness, censoring, discrimination, Brier score, calibration and conditional patient bootstrap intervals. It reports paired Brier uncertainty and center, age and recorded-sex results where there is sufficient support.

| Verification | Actual result |
| --- | --- |
| Fictional run | Exit 0. Scored 480 invented timelines with the original model and frozen mapping. The invented outcomes were 120 qualifying admissions, 80 competing deaths, 40 early censorings and 240 full event-free horizons. The original files passed checksum checks. |
| Real run | Exit 2. The approved ARIC Visit 4 cohort release and reviewed admission-code, predictor, mortality and surveillance mappings are still required. Zero real patients were scored and no external validation metrics were generated. |
| Test suite and saved outputs | **483 tests passed in 92.83 s** in Python **3.14.4**, including 14 transfer checks. Independently recomputed fixture AUROC, Brier score, calibration gaps and frozen-bin memberships, and reconciled subgroup totals. Git diff whitespace checks passed. |

```powershell
.\.venv\Scripts\python.exe validate_nhefs_transfer.py --smoke --name milestone18
.\.venv\Scripts\python.exe validate_nhefs_transfer.py --name missing-approved-source
.\.venv\Scripts\python.exe -m pytest -q --basetemp data/milestone18_pytest
```

[Fictional run status](results/longitudinal/nhefs/independent_validation/fixtures/milestone18/status.json) | [Primary run status](results/longitudinal/nhefs/independent_validation/blocked/missing-approved-source/status.json)
