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

- Cache and validate against MIT-BIH Arrhythmia and Noise Stress Test databases, with documented annotation/noise protocols.
- Confirm sensor, microcontroller, ADC units/limits, acquisition frequency and anti-aliasing; calibrate quality thresholds.
- R-peak detection, segmentation, features, dataset preparation/EDA, baseline classification, evaluation and Streamlit dashboard.
- Prevent patient-level leakage in future model development; distinguish abnormality labels from future cardiovascular risk outcomes.
- Semester 2: explainable AI, agentic AI, reinforcement learning and personalized cardiovascular risk prediction.
