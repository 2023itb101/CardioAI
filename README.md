# CardioAI — ECG filtration and dataset validation

An Explainable Agentic AI Framework with Reinforcement Learning for Personalized Cardiovascular Risk Prediction.

Milestone 1 implements an **offline ECG filtration engine**; Milestone 2 adds acquisition and paired-record filtration validation. This is a research prototype, not a medical diagnostic tool. ECG abnormality classification and future cardiovascular risk prediction are different tasks; neither is implemented here. Explainable AI, agentic AI and reinforcement learning belong to Semester 2.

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

Milestone 2 adds the paired real-record validation below. Later dataset preparation must prevent patient-level leakage. No R-peak detection, segmentation, feature extraction, models or dashboard are included.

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

`src/dataset_loader.py` obtains MIT-BIH Arrhythmia references **118 and 119** and their twelve Noise Stress Test variants at **−6, 0, 6, 12, 18 and 24 dB**. Cache directories are `data/mitdb/1.0.0/` and `data/nstdb/1.0.0/`; full datasets and pure `bw`, `ma`, `em` noise records are not downloaded. Only paired records needed for this milestone are acquired. Database version, decoded checksums, initial samples, both named leads (**MLII**, **V1**), **360 Hz**, **mV** units and **650000 samples** are checked. `metadata.json` includes SHA-256 hashes of every cached file. Nonempty corrupted cache files fail verification; remove the identified damaged file and rerun `--download-only` to repair it.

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
