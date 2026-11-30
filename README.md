# CardioAI — Milestone 1

An Explainable Agentic AI Framework with Reinforcement Learning for Personalized Cardiovascular Risk Prediction.

This milestone implements only an **offline ECG filtration engine**. It is a research prototype, not a medical diagnostic tool. ECG abnormality classification and future cardiovascular risk prediction are different tasks; neither is implemented here. Explainable AI, agentic AI and reinforcement learning belong to Semester 2.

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

## Files and outputs

- `src/preprocessing.py`: filtering, input validation, CSV loading, Welch PSD and timing.
- `src/signal_quality.py`: flatline, known-limit clipping, relative variation flags and reference metrics.
- `src/visualization.py`: noninteractive time and frequency comparison graphs.
- `tests/test_preprocessing.py`: numerical, validation, quality, plotting and CSV integration checks.
- `data/`: local input/cache directory; datasets are not downloaded by this milestone.
- `results/ecg_comparison.png`, `results/psd_comparison.png`: saved comparison graphs.
- `results/ecg_signals.csv`: time, raw, filtered and (synthetic runs only) clean reference.
- `results/metrics.json`: parameters, versions, filter-only timing, quality flags and actual measurements.
- `STUDY_GUIDE.md`: equations, interpretation and limitations.
- `PROGRESS.md`: executed checks, measured results and pending work.

The elapsed time includes validation/copying and filtration, excluding synthesis, metrics, I/O and plotting. Full-recording reference metrics are always reported for synthetic runs. Separately labelled interior metrics exclude three seconds at each edge when enough samples exist. Clean-reference filtration is also measured to expose inherent distortion. Undefined or infinite metrics are JSON `null`; quality flags are engineering heuristics with potential false positives, not clinically validated scores.

Dataset validation using MIT-BIH Arrhythmia and Noise Stress Test databases is pending. Later dataset preparation must prevent patient-level leakage. No R-peak detection, segmentation, feature extraction, models or dashboard are included.
