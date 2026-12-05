# Milestone 1 study guide

## Samples, frequency and Nyquist

For uniform sampling frequency `fs` Hz, sample `n` occurs at `t[n] = n/fs` seconds. Nyquist frequency is `fN = fs/2`. Analog frequencies above it can alias into lower frequencies during acquisition; subsequent digital filtering cannot reliably undo aliasing. Hardware anti-alias filtering and an accurate sampling rate are therefore necessary. For this engine, `0 < fHP < fLP < fN`. At 250 Hz, Nyquist is 125 Hz and the default 0.5/40 Hz cutoffs are valid. A 50 Hz notch needs `fs > 100`; a 60 Hz notch needs `fs > 120`.

## Butterworth response and order

A Butterworth response is maximally flat near its passband. The analog low-pass prototype of order `N` has squared magnitude

```text
|HLP(jΩ)|² = 1 / (1 + (Ω/Ωc)^(2N)).
```

Its high-pass counterpart is

```text
|HHP(jΩ)|² = 1 / (1 + (Ωc/Ω)^(2N)).
```

Here `Ω` is analog angular frequency and `Ωc` is the cutoff. Far into the stopband, each single-pass fourth-order stage approaches a slope of 80 dB/decade. Higher order sharpens rejection but increases sensitivity to numerical errors and transients. SciPy uses the digital sampling rate to design filters with cutoffs expressed in Hz. Each single-pass stage has gain `1/sqrt(2)` (approximately −3.01 dB) at its own cutoff. See [SciPy Butterworth design](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html).

For a digital interpretation, the bilinear transform maps `s = 2 fs (1-z^-1)/(1+z^-1)`. Prewarping uses `Ω = 2 fs tan(π f/fs)` so the specified digital cutoff corresponds to the prototype cutoff. Thus the analog power law should not be applied directly to `f/fc` near Nyquist. This engine designs two separate fourth-order stages, an eighth-order cascade in one direction, rather than calling a fourth-order band-pass design and assuming it means fourth order in total.

## Second-order sections (SOS)

An IIR filter depends on previous outputs as well as input samples. Instead of one high-degree numerator and denominator polynomial, write the transfer function as a cascade of biquads:

```text
H(z) = product_k [(b0k + b1k z^-1 + b2k z^-2)
                 / (a0k + a1k z^-1 + a2k z^-2)].
```

Each SOS row contains `[b0, b1, b2, a0, a1, a2]`. With `a0=1`, a section follows

```text
y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2]
       - a1 y[n-1] - a2 y[n-2].
```

Small sections reduce floating-point sensitivity. The two Butterworth designs each provide two SOS rows; an optional notch adds one. We stack these rows before processing.

## Forward-backward processing and boundaries

Apply the cascade forward and then backward. For real coefficients away from boundary effects,

```text
Heffective(e^jω) = H(e^jω) H(e^-jω) = |H(e^jω)|².
```

Phase cancels, while magnitude is squared. Each stage's cutoff therefore becomes approximately −6.02 dB after both passes, rather than −3.01 dB; the other stage's gain also contributes. The effective cascade order doubles from 8 to 16 without a notch (10 to 20 with a notch). Zero phase does not mean zero distortion: removed frequency content stays removed.

`sosfiltfilt` extends both ends using odd symmetry and initializes the filter at boundaries. This implementation explicitly uses its default padding formula:

```text
padlen = 3 * (2 * number_of_sections + 1
              - min(number_of_zero_b2, number_of_zero_a2)).
```

The recording must contain more samples than `padlen`. Padding reduces transients but cannot eliminate them, especially with short records or a slow high-pass cutoff. See [SciPy SOS forward-backward filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html).

Processing needs future samples and recording boundaries. It is offline, not continuous real-time filtering. Chunking recordings independently would introduce new boundaries and cannot be assumed equivalent. A future real-time engine would require causal filtering, retained state and explicit treatment of delay.

## Why the mains notch is optional

DC-powered hardware does not inherently supply a 50/60 Hz AC component, but environmental electromagnetic coupling, electrodes and cables can introduce it. Power source alone cannot establish whether interference exists. Start with no notch, inspect acquisition conditions and PSD, then enable 50 or 60 Hz only when appropriate. The default low-pass already rejects much of this region, so a notch may add little benefit and can add transients.

A notch suppresses a narrow band around `f0`; quality factor is `Q = f0 / bandwidth` for the single-pass −3 dB bandwidth. The default `Q=30` gives a nominal 50/30 ≈ 1.67 Hz bandwidth at 50 Hz. Forward-backward processing changes the final response. The notch is designed with `iirnotch`, converted to SOS, and included in the cascade.

## Welch power spectral density

Welch estimation divides the recording into overlapping windows, calculates a windowed periodogram for each and averages the results. Let each segment contain `L` samples, let `w[n]` be the window, and let `K` be the number of segments. A two-sided form is

```text
Sk(f) = |sum_n w[n] (xk[n] - mean(xk)) exp(-j 2π f n/fs)|²
        / (fs * sum_n w[n]²)
PSD(f) = (1/K) * sum_k Sk(f).
```

For real input, a one-sided PSD doubles interior positive-frequency powers, retaining DC and Nyquist without doubling. The code uses Hann windows, 50% overlap, mean averaging and constant detrending. Default segment length is four seconds, capped by recording length. With 250 Hz sampling and 1000-sample segments, bins are spaced `fs/L = 0.25 Hz`. Averaging reduces variance while segment length limits frequency resolution. PSD units are input-unit²/Hz; integrating the PSD approximates detrended signal power. Constant detrending means this plot is not a DC-offset measurement. See [SciPy Welch PSD](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html).

## Reference-based evaluation

Let `s[n]` be a known clean, aligned reference and `y[n]` the noisy or filtered signal, with `e[n] = y[n]-s[n]`:

```text
SNR_dB = 10 log10(sum(s[n]²) / sum(e[n]²))
RMSE = sqrt(mean(e[n]²))
r = sum((s-mean(s)) * (y-mean(y)))
    / sqrt(sum((s-mean(s))²) * sum((y-mean(y))²)).
```

These SNR values include DC; no baseline fitting or reference filtering is applied to improve the comparison. Negative SNR means squared error exceeds reference power. RMSE retains the signal's amplitude units. Pearson correlation is insensitive to a constant offset, so it must be interpreted alongside RMSE and SNR. Correlation is undefined for constant signals. Perfect nonzero matches have infinite SNR; zero reference power is also a special case. Non-finite metrics are exported as JSON `null`.

The [NeuroKit2 simulator](https://neuropsychology.github.io/NeuroKit/functions/ecg.html#ecg-simulate) generates the reference using ECGSYN with `noise=0` and a fixed seed. We add deterministic baseline wander, DC, high-frequency sinusoidal noise and optional 50 Hz interference. Ordinary CSV measurements have no known clean truth; these reference metrics cannot be inferred from them.

The demo reports whole-record metrics, a separate three-second exclusion at each boundary, and clean-reference filtration distortion. Edge exclusion is an analysis convention, not evidence that every transient has ended. Results describe this synthetic construction only.

## Quality indicators and interpretation

- Flatline: scan consecutive adjacent differences with absolute value at most `1e-6` input units. A run with `m` qualifying differences spans `m/fs` seconds. Flag durations of at least one second by default. Slow drift can satisfy this heuristic.
- Clipping: with known lower/upper ADC limits in the same signal units, count samples at or beyond either limit. Report the fraction; otherwise report unknown, not “no clipping.” Evaluate the acquired signal before filtering, since filtering can hide saturation. Voltage conversion requires correspondingly converted ADC limits.
- Variation: calculate `median`, `MAD = median(abs(x-median(x)))`, and robust scale `1.4826*MAD`. If this is zero, fall back to `(Q75-Q25)/1.349`. Divide peak absolute deviation by scale and flag a ratio greater than 8. If both scales are zero, use infinity for a nonzero deviation and zero for a constant recording.

These defaults are configurable engineering heuristics. Sparse normal QRS complexes can produce high variation ratios, and the default synthetic filtered ECG does trigger that flag. This is a documented false-positive possibility, not evidence of clinical artifact. Calibration requires known units, hardware and representative data.

## Scope and scientific limits

The default 0.5–40 Hz passband is for rhythm analysis. It can distort ST segments, slow morphology and high-frequency details; neither clinical diagnostic fidelity nor future cardiovascular risk prediction is established. Synthetic tests establish numerical behavior, not performance on patients. Milestone 2 below adds limited paired real-record validation, with locally cached data and patient-level separation required before any learned model evaluation. Sensor specifications, sampling accuracy, ADC limits and units are unconfirmed. Milestone 3 below adds detection and segmentation; learned algorithms remain unimplemented.

## Milestone 2: paired-record methodology

The benchmark uses references 118/119 and six variants each at nominal SNRs −6, 0, 6, 12, 18 and 24 dB from the [Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/). The preconstructed variants use electrode-motion noise, which overlaps ECG frequencies and can resemble cardiac morphology. Simple frequency filters cannot reliably separate all such contamination from the underlying ECG. This experiment does not separately validate pure baseline-wander or muscle-artifact recordings.

The documented schedule has a noise-free learning interval `[0,300)` seconds and noisy intervals `[300+240k,420+240k)` for integers `k >= 0`, separated by noise-free intervals. At 360 Hz, convert boundaries to sample indices by multiplication. Intervals are half-open; each sample belongs to exactly one interval. The record is 650000 samples (about 1805.556 seconds), so the last noisy interval `[1740,1805.556)` is partial. There are seven noisy intervals, six later noise-free intervals and one learning interval.

Process the complete recording first, then select evaluation samples. Filtering separately cropped windows would create artificial boundaries inside the record. This benchmark includes the actual recording boundaries and noise-switching transitions; it makes no claim to eliminate all transient error. Pooled metrics concatenate already-filtered samples of one interval type and then calculate the metric. Do not calculate an arithmetic mean of segment SNRs in dB, or treat disconnected intervals as a continuous input to filtering/PSD. Example PSDs use one continuous noisy interval.

### Units, calibration and alignment

WFDB converts ADC values using `physical = (digital - baseline) / adc_gain`. ADC gain units here are counts/mV. Both files must identify the requested lead by name, use 360 Hz and mV, and contain 650000 samples. The loader checks the digital checksum modulo 65536, accepting equivalent signed/unsigned representations, and checks each first sample against the header. SHA-256 hashes provide exact cached-file provenance.

Actual initial noise-free physical differences equal approximately −5.12 mV. Define `b0 = median(observed-reference)` on the first five minutes and `observed_aligned = observed-b0`. Verify that `max(abs(observed-reference-b0))` is within one ADC step before accepting this calibration. The code removes only this fixed initial offset from the full observed recording; it never modifies the reference, fits a gain, chooses a lag or rescales to nominal SNR. Later noise-free intervals are checked for reference waveform agreement up to a constant offset, but those offsets are **not** removed from the primary metric.

The [NST generator](https://physionet.org/physiotools/wag/nst-1.htm) can retain offsets when noise gain changes to preserve continuity. Thus a protocol-labelled noise-free interval does not necessarily match the original reference's DC level. “Reference” also does not mean an intrinsically artifact-free physiological recording.

Annotation equality is audited independently. Record 119 has 35 position differences, maximum 31 samples, between current MIT-BIH and NST annotation files; labels and counts agree. This is consistent with [PhysioNet's history of corrected 119 annotations](https://archive.physionet.org/cd-updates/), though the benchmark does not infer the cause of every individual edit. No waveform shift is applied. Sample alignment is established by matching the initial and subsequent quiet waveforms. Annotations are not used for beat detection or interval selection.

### Metrics and nominal SNR

The primary metrics reuse the Milestone 1 equations on the original reference `r`, aligned observed `x` and filtered output `y`:

```text
SNR_in = 10 log10(sum(r²) / sum((x-r)²))
SNR_out = 10 log10(sum(r²) / sum((y-r)²))
improvement = SNR_out - SNR_in
RMSE_out = sqrt(mean((y-r)²)).
```

These absolute metrics include baseline mismatch. Negative improvement is a valid result: the output's squared error exceeds the input's. The 0.5 Hz high-pass removes baseline present in the original ECG, while the reference remains unfiltered, so waveform error can increase even as the plot looks cleaner. Pearson correlation ignores constant offsets and complements, rather than replaces, RMSE/SNR.

Secondary `centered_` metrics use `r-mean(r)`, `x-mean(x)` and `y-mean(y)` within the evaluated interval or pooled sample set. They help distinguish constant baseline errors from varying waveform errors. Pooled centering uses one mean over the pooled samples, so different offsets between quiet intervals remain in the pooled error. Centering does not remove baseline wander or electrode artifact and must not be presented as identical to the absolute metric.

The dataset's nominal SNR is not the same calculation. NST estimates signal power using QRS amplitude and noise power using robust measurements of short noise chunks. Its scale depends on the source ECG/noise pair. Therefore measured input SNR need not equal the record's nominal label, and noise-free intervals should not be assigned that nominal SNR as their measured value. The nominal level remains a condition label in exported rows.

### Filter order and controls

Order 2/4/6 refers to each single-pass high-pass/low-pass stage. With order `N` per stage, the cascade has order `2N`, forward-backward effective order `4N` without a notch. Changing order changes transition roll-off and the complete waveform response. All comparisons retain 0.5/40 Hz cutoffs and identical evaluation samples; no order is selected using a hidden favourable subset. The adapter changes only the SOS coefficients and padding requirement while inheriting filtering, timing, validation and PSD from the working engine.

Each original reference is also filtered with every order under the same interval schedule. This control records distortion rather than assuming the filtered reference is ground truth. Exact reference-versus-itself input SNR is infinite; exports represent it as null/blank, with input RMSE zero. Undefined correlation is also null. Time measures validation, copying and full-record filtering, excluding downloads, metrics and plots. Timings are repeated across interval rows and should be counted only once per processing operation.

Primary comparisons keep notch disabled. A separate controlled experiment adds `A sin(2π f0 t)` with default `A=0.1 mV` peak and `f0=50 Hz`, then compares order 4 with/without the matching notch. The known contamination is present in that experiment even if the native dataset has no narrow mains peak. These results do not establish that a notch is appropriate for every recording. DC sensor power cannot prevent environmental mains coupling; inspect actual acquisition/PSD evidence before deciding to enable a notch.

### What this experiment can establish

The exported values test numerical filtration on these specific paired recordings and intervals. Two underlying ECG records cannot establish population-level clinical performance. Variants, leads and intervals are correlated observations. Future patient-based splits must keep all derivatives together, and broader validation needs more patients, artifact types and acquisition systems. The filtration benchmark does not implement detection, classification or risk prediction; Milestone 3 adds a separate detection benchmark below.

### Actual findings from the executed benchmark

On 2026-11-30, orders 2/4/6 each worsened absolute SNR in **9 of 24** pooled noisy cases. Their improvement ranges were respectively **−16.638 to +12.570**, **−16.577 to +12.385**, and **−16.533 to +12.374 dB**. Higher order did not yield a consistent improvement. Order 4 improved SNR in all nominal −6/0/6 dB cases, had mixed results at 12 dB, and worsened it in every 18/24 dB case. Even mean-centered order-4 improvement ranged from **−11.348 to +9.992 dB**; electrode-motion contamination cannot be solved simply by discarding baseline offset.

Order-4 clean-reference RMSE over samples belonging to the noisy schedule was **0.876642 mV** (118 MLII), **0.547276 mV** (118 V1), **0.867321 mV** (119 MLII), and **0.585363 mV** (119 V1). The corresponding centered RMSE values were **0.134407**, **0.197795**, **0.155138**, and **0.237101 mV**. This difference quantifies the contribution of mean baseline removal, while residual centered error shows changes beyond a constant shift. These reference controls contain no added electrode-motion noise.

The added-50-Hz experiment found a notch output-SNR benefit of only **0.000233–0.028301 dB** relative to the same order-4 filter without notch. That small result is consistent with attenuation already provided by the 40 Hz low-pass; it is not a reason to enable notch by default. All measurements are saved, including later quiet-interval failures: order 4 worsened absolute SNR in **10 of 24** pooled later-noise-free cases.

After fixed-offset calibration, initial learning-interval residuals are near floating-point roundoff, so their input SNRs can be around 300 dB instead of mathematically infinite. The resulting huge negative SNR changes reflect a near-zero denominator and reference distortion, not a physically meaningful 300 dB loss of recording quality. Use RMSE and the clean-reference controls to interpret these intervals. This numerical special case does not affect the noisy-case ranges above. The final suite passed **88 tests**; this establishes the tested numerical behavior, not clinical accuracy.

## Milestone 3: R-peak detection and heartbeat segmentation

### Detection algorithm and explicit preprocessing

The documented [NeuroKit ECG peak API](https://neuropsychology.github.io/NeuroKit/functions/ecg.html#ecg-peaks) is called with `method="neurokit"` and `correct_artifacts=False`. Installed NeuroKit2 0.3.0 was inspected to verify that `ecg_peaks` does not clean the supplied ECG. We do not use `ecg_process`, `ecg_clean`, artifact correction, automatic inversion or morphology-specific parameter changes.

The [method implementation](https://neuropsychology.github.io/NeuroKit/_modules/neurokit2/ecg/ecg_findpeaks.html) takes the ECG gradient's absolute value, smooths it over 100 ms, and compares it with 1.5 times a 750 ms moving average. Above-threshold regions are QRS candidates. Candidates shorter than 0.4 times the mean candidate duration are rejected. The most prominent positive local maximum in each accepted region is selected, subject to a 300 ms minimum spacing. All these installed defaults are retained.

Conceptually, with `MA` denoting a boxcar moving average:

```text
g[n] = abs(gradient(x)[n])
s[n] = MA_100ms(g)[n]
threshold[n] = 1.5 * MA_750ms(s)[n]
candidate[n] = s[n] > threshold[n].
```

Gradient smoothing is part of peak detection. It does not imply an extra pass through the ECG filtration engine. The wrapper either detects the supplied signal directly or, only when explicitly requested for raw data, applies the existing filter once. Passing `input_kind="filtered", filter_raw=True` is rejected. The benchmark compares direct raw detection against one complete-record application of the default 0.5–40 Hz engine followed by detection. The raw branch deliberately tests the method without its normally recommended cleaned input.

No-detection and single-detection results are valid outcomes, not exceptions. Invalid empty ECG arrays, non-finite samples or unsupported shapes raise `ValueError`. Very short valid arrays return `insufficient_samples` without calling the detector; constant signals return no peaks. A nonzero rounded 100 ms smoothing length is required. Returned locations are sorted unique integer samples on the original grid, with no delay correction or index relocation.

Positive-maximum selection can fail for inverted/biphasic morphology or select a different fiducial than the expert. Electrode motion can resemble QRS activity. The 300 ms spacing can suppress closely spaced beats (roughly a 200 bpm limit), and fixed thresholds need not work across every rhythm. These are limitations, not reasons to tune this benchmark after observing its errors.

### RR and average heart rate

For sorted unique peak samples `p[0], ..., p[K-1]` and sampling frequency `fs`:

```text
RR_seconds[i] = (p[i+1] - p[i]) / fs
RR_milliseconds[i] = 1000 * RR_seconds[i]
average_HR_bpm = 60 / mean(RR_seconds)
               = 60 * fs * (K-1) / (p[K-1] - p[0]), for K >= 2.
```

For RR intervals 1.0 and 0.5 seconds, this average is 80 bpm, not the 90 bpm obtained by averaging instantaneous rates 60 and 120. With fewer than two peaks, RR arrays are empty and heart rate is `None`. No artificial rate is returned. Consecutive full-record detections are used; no rate is calculated across concatenated separated noise intervals. There is no ectopic removal, missed-beat correction, interpolation or HRV analysis. Detector errors propagate into these quantities.

### Fixed windows and sample alignment

Given durations `Tpre` and `Tpost` in milliseconds:

```text
pre = floor(Tpre * fs / 1000 + 0.5)
post = floor(Tpost * fs / 1000 + 0.5)
heartbeat_i = ECG[p[i]-pre : p[i]+post]
relative_time[j] = (j-pre) / fs, 0 <= j < pre+post.
```

Half-up rounding is explicit, avoiding ambiguity in half-sample cases. Both durations must be positive and round to at least one sample. Defaults 200/400 ms at 360 Hz give `pre=72`, `post=144`, width 216 and peak column 72. The right endpoint is excluded. A window is complete only if `p[i]-pre >= 0` and `p[i]+post <= recording_length`. Skip other windows and report their count; return a correctly shaped `(0, width)` array if none remain.

Each returned row is a copy of its original slice, with original peak, start and exclusive stop indices retained. No padding, amplitude normalization, alignment shifting or time warping occurs. Adjacent windows may overlap. A fixed 600 ms excerpt can contain part of another beat or omit part of the current cycle; it is not a physiological boundary detector. The raw/filtered heartbeat figures independently show the first three complete detections, which need not represent the same expert beats and lie in the initial noise-free learning period for NST.

### Expert annotation selection

Only standard beat events in the [PhysioNet annotation table](https://physionet.org/static/lightwave/doc/annotations.html) are retained: `N L R B A a J S V r F e j n E / f Q ?`. This includes normal, bundle-branch, supraventricular, ventricular, escape, fusion, paced and unclassified/learning beat events. Non-beat rhythm, artifact, waveform and pacemaker-spike markers are excluded, including `+`, `~`, `|`, `^`, flutter markers and nonconducted P waves. This is event selection, not beat-type classification. All retained beats are evaluated, including ectopic beats; no normal-only subset is selected.

The actual reference selection is 2278 beats for 118 (`R=2166, A=96, V=16`) and 1987 for 119 (`N=1543, V=444`). Respectively 23 and 107 non-beat annotations are excluded. Local WFDB reads supply these events. For paired comparisons, use the current MIT-BIH `atr` file consistently for both original and NST ECG, since the latter retain older 119 positions. The loader's annotation-position differences remain in metadata; no waveform or annotation is shifted to improve scores. Expert beat fiducials need not coincide with an identical positive maximum in every lead.

### One-to-one temporal matching

With tolerance `tau` milliseconds, a detection `d` and expert sample `r` are eligible when

```text
abs(d-r) * 1000 / fs <= tau.
```

The default 150 ms equals 54 samples at 360 Hz, inclusive. Tolerance is configurable and positive. Sort both event lists; reject duplicate input events for evaluation. At each step, match the earliest feasible pair; otherwise discard whichever event is too early to match any remaining opposite event. Each detection and expert event is used at most once. This chronological greedy rule maximizes match count for a fixed tolerance, but is not nearest-neighbour matching and does not minimize total timing error. Tests compare its match count with an independent dynamic-programming optimum.

Detection and matching operate on full recordings. For NST interval reports, matched pairs and missed references follow the expert sample location; unmatched detections follow their own sample location. Thus a matched detection just across an interval boundary stays with its expert anchor and is not counted again. Interval TP/FP/FN totals and the three pooled-type totals each reproduce the full-record counts. The noisy/quiet protocol is reused from Milestone 2 without adjusting it to observed performance. Reference controls are reported over their full recording only.

### Performance and localization formulas

```text
TP = number of matched pairs
FP = number of unmatched detections
FN = number of unmatched expert beats
precision = TP / (TP+FP)
recall = TP / (TP+FN)
F1 = 2*TP / (2*TP+FP+FN)
error_ms[i] = (detected_sample[i] - expert_sample[i]) * 1000 / fs
MAE_ms = mean(abs(error_ms))
timing_RMSE_ms = sqrt(mean(error_ms²)).
```

Zero denominators give precision/recall/F1 zero by explicit convention. Timing statistics are undefined with no matched pairs and exported as JSON null/CSV blank. Mean signed, median absolute and 95th-percentile absolute errors are also saved. Positive signed error means a late detection. There is no natural point-event true-negative count, so sample-based specificity/accuracy is not reported. Timing describes matched events only; it can look good while recall is poor. The permissive 150 ms tolerance may conceal substantial localization error.

The summary across the two references and both leads sums TP/FP/FN before computing precision/recall/F1 (micro pooling); it does not average F1 values. Leads and noise variants are correlated repeats, so these pooled scores are descriptive counts, not estimates from four independent patients.

### Actual findings and interpretation

With fixed detector defaults and no test-record-specific tuning, noisy-interval micro F1 changed from raw to filtered as follows: **−6 dB: 0.434662 → 0.511202; 0 dB: 0.723929 → 0.735173; 6 dB: 0.892435 → 0.874596; 12 dB: 0.958366 → 0.951197; 18 dB: 0.988809 → 0.986316; 24 dB: 0.997581 → 0.996510**. Individual noisy cases improved in 9, tied in 1 and worsened in 14 out of 24. F1 changes ranged **−0.026662 to +0.165940**. Filtration does not guarantee better detection, and waveform SNR improvement alone is not a surrogate for peak-detection accuracy.

On reference recordings, raw F1 ranged **0.998244–1.000000** and filtered F1 **0.998684–1.000000**. Both 119 leads reached F1=1 within tolerance, yet their mean absolute timing error differed by lead: filtered MLII **1.817368 ms**, filtered V1 **23.382542 ms**. Thus perfect event counts do not demonstrate exact localization or clinical correctness. At −6 dB many false/missed detections remain despite filtration.

All 122941 detected peaks produced complete windows in this run, with zero actual boundary skips; separate boundary tests verify that incomplete windows are correctly skipped. The benchmark saved 872 metric rows, 56 runs and 88 PNGs. Final test results and independent artifact verification are recorded in `PROGRESS.md`. Only two underlying reference ECGs and primarily electrode-motion contamination are represented. This is a descriptive development experiment, not independent clinical validation. Milestone 4 below adds feature extraction; machine learning, risk prediction and Semester 2 techniques remain unimplemented.

## Milestone 4: heartbeat features and recording-level variability

### The observation and its provenance

One feature row represents one complete finite heartbeat window around a detected peak, not an independently sampled patient. The function accepts the ECG, its sampling frequency, the full detected peak sequence, segmented heartbeat samples and recording identifier. It verifies exact window-to-recording alignment. Existing `HeartbeatSegments` objects preserve their own geometry; plain arrays require the complete retained-window order and matching configured pre/post durations. Boundary beats without complete windows are omitted by segmentation, but remain in the original RR context.

There are **21 numeric candidate features** and **10 metadata columns**. Identifiers/channel, peak sample/time, sampling frequency, amplitude unit, segment bounds, local interval count and fixed-region availability are metadata. They are excluded from `FEATURE_COLUMNS`, plots of feature correlations and any future default predictor input. No expert annotation labels enter the extraction pipeline. The schema and definitions accompany CSV outputs because CSV does not retain DataFrame attributes.

### Temporal feature definitions

Let the full sorted peak sequence be `p[0], ..., p[K-1]`. Define interval `I[j] = 1000 * (p[j+1]-p[j])/fs` in milliseconds, with `0 <= j < K-1`. At peak `i`, configured context counts `B` before and `A` after select

```text
W_i = I[max(0, i-B) : min(K-1, i+A)]
```

using an exclusive right endpoint. This is a window of intervals, not seconds or complete heartbeat windows. The default `B=A=5` gives up to ten intervals. Context is truncated at record edges, never reflected, padded or imputed. By default at least two intervals are required for the local mean/rate; sample SD always requires at least two. The count actually available is saved as metadata.

| Feature | Definition | Units / missing cases |
| --- | --- | --- |
| `previous_rr_ms` | `I[i-1]` | ms; missing for the first detected peak |
| `next_rr_ms` | `I[i]` | ms; missing for the last detected peak |
| `previous_next_rr_ratio` | `I[i-1] / I[i]` | dimensionless; missing if a neighbour is absent |
| `local_mean_rr_ms` | `mean(W_i)` | ms; missing below configured interval minimum |
| `local_std_rr_ms` | `sqrt(sum((W_i-mean(W_i))²)/(len(W_i)-1))` | ms; sample SD, missing with fewer than two or below configured minimum |
| `rr_deviation_ms` | previous RR minus local mean | ms; missing if either input is unavailable |
| `local_heart_rate_bpm` | `60000 / mean(W_i)` | beats/min; missing if the mean is unavailable |

Duplicate, noninteger, negative or unordered peaks are rejected to prevent zero/negative RR or silent row reordering. A single retained beat can still have RR context if other original peaks were skipped only for segmentation. No detection at a location is inferred merely to fill a neighbour. Missing detections in the detector's sequence may still cause a long RR; these functions cannot recover the true beat without additional validation.

Next RR and its ratio require a future peak. Local context with `A>0` also uses future intervals. Post-peak segmentation and forward-backward filtration already require future samples. This implementation is therefore **offline**; future-dependent features must be reconsidered for any causal deployment. Their presence does not authorize random beat-level train/test splitting.

### Morphological and sample-statistical features

For a segment `x[0], ..., x[L-1]`, its detected peak column `c`, sample mean `mu`, and population central moments `m_k = mean((x-mu)^k)`:

| Feature | Formula | Units for input amplitude unit U |
| --- | --- | --- |
| `r_amplitude` | `x[c]` | U |
| `amplitude_max` | `max(x)` | U |
| `amplitude_min` | `min(x)` | U |
| `amplitude_peak_to_peak` | `max(x)-min(x)` | U |
| `amplitude_mean` | `sum(x)/L` | U |
| `amplitude_median` | median of segment samples | U |
| `amplitude_std` | `sqrt(m_2)` | U |
| `amplitude_variance` | `m_2` | U² |
| `energy` | `sum(x²)` | U², discrete sample energy |
| `rms` | `sqrt(mean(x²))` | U |
| `skewness` | `m_3 / m_2^(3/2)` | dimensionless |
| `kurtosis_excess` | `m_4 / m_2² - 3` | dimensionless |
| `qrs_region_energy` | squared-amplitude sum in configured fixed region | U² |
| `qrs_to_total_energy_ratio` | fixed-region energy / total segment energy | dimensionless |

These amplitude moments use **population** denominators (`ddof=0`), unlike the sample SD used for local RR and recording-level SDRR/SDNN. Skewness and kurtosis use uncorrected population standardized moments; kurtosis is Fisher excess, subtracting three. Their definitions can be compared with [SciPy skew](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.skew.html) and [kurtosis](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kurtosis.html). The implementation calculates these moments directly with NumPy. Constant segments have zero variance and undefined skewness/kurtosis, returned as NaN; floating-point mean roundoff must not create false standardized moments. A zero-energy segment has undefined energy ratio, not a fabricated zero ratio.

R amplitude is the sample at the supplied detector location; it need not be the segment maximum or a clinically adjudicated R fiducial. No extra baseline correction, amplitude normalization, beat stretching or filtering is performed during extraction. Statistics depend on the supplied processing stage, window length, lead polarity and amplitude units. With inputs in mV, amplitudes/RMS are mV and energy/variance are mV². A constant offset affects amplitude moments and uncentered energy.

### Fixed QRS-energy region and sampling dependence

The default fixed region is `[R-50 ms, R+50 ms)`. Convert each duration using `floor(duration_ms*fs/1000 + 0.5)`, matching existing segmentation rounding. At 360 Hz this is 18 samples on each side, or columns `[54:90)` of a default 216-sample window centered at column 72. The energy region includes 36 samples. The complete region must fit in the supplied heartbeat; otherwise both its energy and ratio stay NaN, with availability metadata false. The region is not silently clipped.

This region does **not** estimate QRS onset, offset or actual clinical QRS duration. Broad or displaced QRS activity can extend outside it, and other activity may lie inside it. No delineation algorithm has been implemented.

Discrete energy increases roughly with sample count/fs for a fixed-duration continuous waveform. `sum(x²)/fs` would approximate an amplitude-squared time integral in U²·s, but the exported `energy` is deliberately the documented discrete sum, not a physical energy in joules. Ratio and RMS are less directly count-dependent but still depend on sampled content, filtering and window geometry. Preserve fs/units and do not compare energy from inconsistent acquisition settings without an explicit protocol.

### Recording variability, masks and NN qualification

An interval between two detected R candidates is not automatically a validated normal-to-normal (NN) interval. Ectopy, missed/extra beats, inaccurate fiducials and artifacts can inflate or distort variability. Default results are labelled `RR_unvalidated`: recording interval SD is **SDRR**, and the successive-change percentage is **pRR50**. `sdnn_ms` and `pnn50_percent` remain missing until the caller explicitly supplies a validated NN mask. This distinction is part of the measurement, not just a warning attached to a normality assumption.

`calculate_hrv` accepts the original chronological RR array in ms. A boolean `valid_mask` rejects artifacts; a boolean `validated_nn_mask`, when supplied, asserts which original intervals are valid NN intervals. For adjudicated beat validity, both endpoint beats must be normal and both touching intervals around an abnormal/rejected beat must be rejected. A beat label alone does not establish artifact-free acquisition. Keep the original sequence and apply masks rather than deleting beats and constructing longer replacement intervals.

Let `M[j]` indicate accepted finite intervals. An eligible successive difference requires `M[j] AND M[j+1]`. Form differences on the original array, then apply this adjacent-pair mask:

```python
accepted = rr_ms[mask]                 # For mean and interval SD only
adjacent = mask[:-1] & mask[1:]
differences = np.diff(rr_ms)[adjacent] # Never np.diff(accepted)
```

For `[1000,1100,500,800,900]` ms with the middle interval rejected, eligible differences are only `[100,100]` ms. Compressing accepted intervals would incorrectly introduce a `1100→800` difference across the rejected interval. NaN intervals remain gaps by the same rule. Infinity/nonpositive finite intervals and malformed masks are rejected; no interpolation or automatic artifact removal occurs.

### Recording-level formulas and minimum data

For `N` accepted original intervals `I`, and `D` eligible original successive differences:

```text
mean interval = mean(I)
average heart rate = 60000 / mean(I), with I in ms
SDRR or SDNN = sqrt(sum((I-mean(I))²)/(N-1))
RMSSD = sqrt(mean(D²))
pRR50 or pNN50 = 100 * count(abs(D) > 50 ms) / len(D).
```

The percentage denominator is the eligible adjacent-difference count in this implementation; some tools use other conventions, so check definitions before comparing numbers. Differences within `1e-9 ms` above 50 are treated as equal to account for floating-point subtraction. At 360 Hz, an exact 18-sample RR change is 50 ms and must not count as greater than 50. This numerical guard is not artifact suppression or threshold tuning.

Mean/rate need one accepted interval. Sample SD needs two accepted intervals. RMSSD/p50 need at least one eligible successive pair, equivalent to three consecutive valid beats when intervals derive from adjacent beats. With no eligible pair, these features remain NaN even if two accepted intervals exist on opposite sides of a gap. In NN mode the same formulas operate on caller-validated intervals, with `sdnn_ms`/`pnn50_percent` populated and RR-specific alternatives missing. The field `mean_rr_ms` denotes the accepted interval mean in either mode; use `interval_kind` to interpret it.

The conventional short-term HRV acquisition discussed by the [ESC/NASPE Task Force](https://academic.oup.com/eurheartj/article-pdf/17/3/354/1312587/17-3-354.pdf) uses five-minute recordings. This prototype adopts **300 seconds as a configurable reporting minimum**, not a universal clinical threshold. It records known full duration, accepted-interval duration, longest contiguous accepted span and separate duration flags. If duration is unknown, its sufficiency flag is unknown. Short-record numerical results are retained as descriptive values with insufficient duration flagged. Even a long record can contain too few or fragmented validated NN intervals. Controlled conditions, recording quality, rhythm qualification and duration affect interpretation. Neither a duration flag nor an individual 600 ms heartbeat window establishes clinical HRV validity.

The demo deliberately does not infer NN intervals or assign autonomic/risk conclusions. Its approximately 30-minute whole-record summaries are not automatically comparable to standardized five-minute or 24-hour measurements.

### Executed feature demonstration and limitations

The default MLII pipeline produced **4265 feature rows**: 2278 for 118 and 1987 for 119, with **21 features + 10 metadata columns**. There were zero skipped boundary segments and all fixed regions fit. **Ten** missing feature values were preserved: per record, one previous RR, one next RR, two neighbour ratios and one previous-RR deviation. Missing values were not zero-filled.

| Reference | Mean RR (ms) | Rate (bpm) | SDRR (ms) | RR RMSSD (ms) | pRR50 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 118 | 792.188796 | 75.739521 | 93.084706 | 113.484330 | 15.158172 |
| 119 | 908.413058 | 66.049249 | 256.572356 | 463.577719 | 64.584383 |

No intervals were removed/interpolated or declared NN; SDNN/pNN50 are missing for both records. These differing values cannot be attributed to clinical autonomic function: detector errors, ectopic beats, recording conditions and duration have not been controlled. Features are numerical descriptions of this supplied ECG processing chain, not validated clinical biomarkers.

The final suite passed **209 tests in 9.95 seconds**. Independent checks recomputed all 21 columns for all rows, including comparison of skewness/kurtosis with SciPy, verified RR variability with integer-grid p50 counting, and checked 441 correlation cells with their pair counts. Seven plots were generated. Feature correlations exclude metadata and use available pairs without imputation; they can reflect mathematical dependence and between-record differences. No inferential significance or independent-patient sample size follows from thousands of beats in two recordings. Keep recording/patient groups together for future splits. No noisy-variant training examples, classification, balancing or model training were added.

## Milestone 5: labeled data, subjects and leakage-aware EDA

### Original-record acquisition and lead eligibility

Use the original [MIT-BIH Arrhythmia release](https://physionet.org/content/mitdb/1.0.0/), not its synthetic NST derivatives. WFDB downloads missing `.hea`, `.dat` and expert `.atr` files into the existing versioned cache. The new full-release adapter is necessary because the previous paired-record loader deliberately accepts only 118/119; neither that loader nor the processing engines are rewritten.

For this release the expected grid is 360 Hz and 650000 samples. Verify the requested original ID against the header, select exactly one MLII lead by name, require mV units, compare decoded checksum modulo 65536 and initial sample with the header, check annotation availability/fs and validate beat locations. Checksum comparison accepts equivalent signed/unsigned encodings. Missing/corrupted files are errors; metadata exclusions are recorded explicitly rather than silently repaired.

Record 114 has reversed signal order, so MLII is channel 1. Records 102/104 do not have MLII and are excluded. The experiment has 46 eligible original records, rather than mixing different leads for an apparently larger dataset. All 48 file sets remain cached for provenance. No NST waveform, repeated noise level or extra channel becomes an independent primary example.

### Label policy and what the target means

Let `s` be the expert beat symbol. Define a partial target function:

```text
y(s) = 0, if s = N
       1, if s is in {L,R,B,A,a,J,S,V,r,F,e,j,n,E}
       undefined, otherwise.
```

The class-1 set includes conduction abnormalities, selected premature/supraventricular events, ventricular events, escape beats and nonpaced fusion. The policy is deliberately N-only for class 0; it is not the broader AAMI N-family grouping. In particular, bundle-branch and escape symbols do not silently become normal. The [standard PhysioNet symbol table](https://physionet.org/static/lightwave/doc/annotations.html) defines the events; the binary aggregation is this project's documented research choice.

Excluded beat symbols are `/` and `f` (paced/paced fusion), plus `Q` and `?` (unknown/unclassified). Excluded standard non-beat codes are the empty code, `[ ! ] x ( ) p t u`, backtick, apostrophe, `^ | ~ + s T * D =`, double quote and `@`. All other/unrecognized codes are excluded too. `F` and `f`, and `N` and `n`, have distinct meanings. Non-beat flutter markers are not relabelled as abnormal heartbeats. An expert N event does not establish a healthy patient, absence of disease or normal rhythm.

The included symbols observed in the final table are `A E F J L N R S V a e j`. `B/r/n` do not occur in the eligible annotation population. The 14-symbol class-1 definition therefore does not imply representative data for every subtype. For example only two `S` and sixteen `e` rows are retained.

### Attach labels after feature generation

For each eligible record, process the complete raw MLII signal using the unchanged default filter, detector and segmenter. Compute all 21 existing features on complete windows, with full original detected-peak context, before reading any annotation labels into the feature table. No label changes signal polarity, detector settings, window geometry or missing values.

Match every standard beat event to full-record detections using the existing inclusive 150 ms chronological one-to-one rule. Only after matching do we exclude unknown/paced matches. Dropping those competitors before matching could attach their detections to another included beat. The chronological rule still maximizes count rather than minimizing timing error, so closely spaced ambiguous events can be assigned incorrectly; full competition does not establish perfect label alignment.

Each retained supervised row must satisfy all of:

1. A detected peak has a complete verified heartbeat feature window.
2. It has a unique expert beat match within tolerance.
3. The matched expert symbol maps to class 0 or 1.

The metadata retains recording/patient, original detected sample, original annotation row index, expert sample/symbol and signed timing error. `annotation_index` points into the complete original WFDB event sequence, not a compressed list of beats. Original annotation indices and detected samples are unique within each recording. The predictor allowlist remains exactly the 21 Milestone 4 columns; numeric metadata such as annotation samples, matching errors, fs and patient keys must not enter a future model via automatic numeric-column selection.

Context RR features still use all original detections, including neighbours later excluded from supervised examples. Rebuilding context from only labelled N/abnormal rows would create artificial intervals across removed beats and introduce annotation-dependent feature generation. Consequently a retained beat can have paced/unknown/unmatched neighbouring detections; no claim of purified physiological context is made.

### Coverage, selection bias and count conservation

For each mapped class or observed beat symbol `c`, report:

```text
detection coverage(c) = matched expert annotations(c) / expert annotations(c)
retention coverage(c) = supervised complete windows(c) / expert annotations(c).
```

Use total counts, not unweighted averages of record percentages. Non-beat annotation counts are also reported, but have no beat-matching coverage. The denominators cover the 46 eligible MLII records; excluded-lead recordings are outside this cohort.

The actual full-record counts obey:

```text
detections = 105020 = 104310 matched + 710 unmatched detections
expert beats = 105078 = 104310 matched + 768 missed expert beats
supervised rows = 104310 - 3892 excluded-symbol matches
                          - 21 included matches without complete windows
                = 100397.
```

Among eligible annotated N events, 74602/74790 matched and 74585/74790 were retained. Among selected abnormal events, 25816/26393 matched and 25812/26393 were retained. Retention is therefore **99.7259% versus 97.7987%**. APC `A` retention is **2443/2546 = 95.9544%**, LBBB `L` **7836/8075 = 97.0402%**, and ventricular `V` **6894/7124 = 96.7715%**. Lower abnormal coverage exposes selection bias: the final class distribution is conditioned on detection and complete segmentation, not just annotation prevalence. Excluded paced/unknown annotations and missing MLII also alter the cohort. A good future classifier on this table would not by itself establish good performance on missed beats or all ECG events.

### Verified patient groups

The [MIT-BIH directory introduction](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm) states that 48 records come from 47 subjects and that 201/202 share one subject. Together those facts establish one two-record group and single-record groups for the others. `RECORD_TO_PATIENT` encodes the released subject relation; it does not derive identity from similar age/sex or assume every record is a new patient. Dataset keys such as `mitdb_subject_201_202` are pseudonymous grouping identifiers, not hospital IDs. Unknown recordings are rejected instead of assigned invented subject membership.

Excluding records 102/104 leaves **46 records from 45 patients**, all contributing at least one supervised row. Both 201/202 must remain on the same side of any future split. If a future database extension changes identity information, revise the verified mapping rather than inferring groups from filename prefixes. NST variants must remain attached to their source patient in any separate robustness work, never added here as independent patients.

### Patient-wise holdout and what reproducibility guarantees

For `P` contributing patients, reserve `ceil(0.2 P)` test patients using a seed-42 permutation of sorted group keys. Enforce only that both binary classes occur in both sets. If needed, take the first later candidate from the same seeded sequence satisfying that feasibility rule; never optimize class ratios, features, model scores or test performance. The actual 45-patient dataset accepted **the first permutation**: 36 train / 9 test patients. This is a reproducible random subject holdout, not a claim to use another study's prescribed MIT-BIH split.

The sets satisfy `train_patients ∩ test_patients = empty`, and their union is the complete patient set. Records 201/202 are in training together. With different beat counts per patient, an 80:20 subject split need not give 80:20 rows: this run yields **77227 training beats / 23170 test beats** (about 76.92:23.08). The split manifest preserves assignments, class counts, seed, candidate number, verified mapping source and dataset/split SHA-256 hashes.

The small cached-record generation test (118/119) produced 4264 supervised rows, but cannot supply a two-class patient holdout: class N occurs in only patient 119. It intentionally does not split or substitute a leaking random-beat split. The full release build completes the holdout.

### Missing values and training-only exploration

Filtration/detection/segmentation are fixed per-record algorithms, not learned preprocessing fitted to the whole dataset. No scaling, imputation, feature selection, oversampling or balancing is performed. **175** feature cells remain missing: **141 train / 34 test**. In the training set, missing counts are previous RR 35, next RR 18, neighbour ratio 53 and RR deviation 35. Missingness need not disappear just because a row has a valid expert label. Future learned preprocessing must be fitted inside training folds and applied unchanged to held-out patients.

Feature statistics, distributions by class, missingness plots and 21×21 correlations are calculated from **training patients only**. Histograms use within-class density for visual comparison; that does not resample or balance the underlying data. Pairwise correlations use available training observations and export pair counts. Test data is used for schema/source verification and descriptive label/patient counts, not feature-distribution exploration, feature selection or performance-based split selection. No predictive model or test score exists in this milestone.

Record-specific morphology and algebraic relationships among energy/RMS/variance can dominate correlations. Beats from one patient are correlated, so thousands of beat rows do not create thousands of independent subjects. The original database intentionally contains enriched arrhythmia cases; neither its label distribution nor this filtered table estimates population disease prevalence.

### Actual build results and verification

| Partition | Patients / records | N rows | Selected abnormal rows | Total |
| --- | --- | ---: | ---: | ---: |
| Full | 45 / 46 | 74585 | 25812 | 100397 |
| Train | 36 / 37 | 58357 | 18870 | 77227 |
| Test | 9 / 9 | 16228 | 6942 | 23170 |

The majority/minority ratio is **74585/25812 = 2.889547:1**, with 74.29% N and 25.71% selected abnormal. Each split contains both binary classes, but rare subtypes are not guaranteed to appear in both. The table has 38 columns: 16 metadata, 21 unchanged numeric candidates and one target.

All **275 tests passed in 10.29 seconds**. Independent verification regenerated all feature columns and checked original expert row/sample/symbol assignments for all 100397 rows, confirmed maximal match counts using a separate sparse bipartite matcher on all 46 eligible records, reconstructed the patient split exactly, checked all 144 source hashes and validated training statistics/correlations and nine PNGs. Large exported CSVs are local regenerable artifacts ignored by Git; per-record compressed caches remain under `data/`. Small manifests and audits document exclusions and provenance.

These labels support **heartbeat-level classification**, not patient diagnosis, future cardiovascular event prediction or clinical validation. Detector-dependent sampling, excluded leads/symbols, arrhythmia enrichment, subtype scarcity, offline future-dependent features and a single random patient holdout remain limitations. Milestone 6 below adds training-only preprocessing and patient-grouped baseline validation.

## Milestone 6: baseline classification and evaluation

### Prediction problem and leakage boundaries

Let `x_i` be the 21-feature vector from a matched complete heartbeat window, and `y_i=1` for an included abnormal annotation or `0` for N. This is an offline binary decision about that window. Labels, annotation symbols, timing errors, recording/patient IDs, peak/sample indices and all remaining metadata never enter `x_i`. The exact ordered allowlist in `feature_columns.json` must agree with the existing feature definitions. A saved pipeline rejects extra, missing, duplicate, reordered, nonnumeric or infinite input columns; missing feature values are permitted.

The existing train/test SHA-256 hashes, complete dataset schema, binary label mapping, original patient identities, class counts and membership are checked before training. Duplicate detected/annotation keys are rejected rather than silently removed. The two recordings 201/202 remain in the same patient group. No ECG processing or dataset regeneration is needed.

The fixed holdout has 77227 beats from 36 patients for training, and 23170 beats from 9 different patients for evaluation. Loading test features to check the schema and count NaNs does not fit any transform. Every learned imputer, scaler and classifier is fitted only on the relevant training partition, following the [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).

### Median imputation and standardization

For feature `j`, learn `m_j = median({x_ij : training x_ij is observed})`. Missing values are replaced with `m_j`. Validation and test values never enter that median. The original CSVs are left unchanged. `SimpleImputer(strategy="median", keep_empty_features=True)` keeps all 21 columns; if an entire fitting-partition column is missing, its fallback is explicitly **0**, because a median cannot be estimated. This is a computational fallback, not a measured physiological value; it is reported in the fold/final audit. See the [official imputation documentation](https://scikit-learn.org/stable/modules/impute.html).

For Logistic Regression, standardize the imputed training values using `z_ij = (x_ij - mu_j) / s_j`, with population standard deviation `s_j` learned on that same fitting partition. A constant feature uses scale 1. Apply those fixed values to validation/test observations. Random Forest needs no standardization. All steps belong to one scikit-learn Pipeline, cloned and refitted per CV fold, then separately refitted on the complete training set.

### Logistic Regression

The model estimates `p(y=1 | z) = 1/(1+exp(-(b + w^T z)))`. Training minimizes weighted binary cross-entropy plus an L2 coefficient penalty. In schematic form, `loss = sum_i a_i[-y_i log(p_i) - (1-y_i) log(1-p_i)] + lambda ||w||^2/2`; scikit-learn expresses regularization through `C`, with larger `C` weakening the penalty. Here `C=1`, `solver="lbfgs"`, `max_iter=3000` and `random_state=42` are fixed; a convergence warning stops the run. Both unweighted and balanced configurations are evaluated. Details of scaling/regularization conventions are in the [official Logistic Regression guide](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression).

Balanced weights for class `k` are `a_k = n/(2*n_k)`, recomputed using only the current fit partition. Weighting changes the training loss, not the dataset or test prevalence. It need not improve F1. A coefficient describes the conditional association per standardized feature in this fitted linear model. Correlated energy/amplitude/temporal predictors, preprocessing and confounding prevent causal or clinical interpretation.

### Random Forest and majority baseline

A Random Forest averages class probabilities from independently randomized decision trees fitted to bootstrap samples. Nodes seek impurity reductions; binary Gini impurity is `G = 1 - p_0^2 - p_1^2`. This experiment fixes **100 trees**, maximum depth **16**, minimum leaf size **2**, `max_features="sqrt"`, bootstrap sampling, `random_state=42`, and at most **4 parallel tree jobs**. These choices bound computation; they were set before held-out evaluation and are not an optimized search. Balanced and unweighted forests use identical remaining conditions. See [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html).

Impurity feature importance sums training impurity reductions attributed to each feature and normalizes the total. Correlated features share importance and continuous/high-cardinality variables may receive biased importance. The plot does not establish causality, diagnostic usefulness or clinical significance. No permutation search or SHAP was implemented.

The majority DummyClassifier always predicts the most frequent fitting-partition class (N here). Its held-out accuracy measures how much apparent success is possible without recognizing an abnormal beat. Its abnormal F1 is zero, balanced accuracy 0.5 and constant-score AUROC 0.5 when both classes occur. AP equals abnormal prevalence for constant scores.

### Patient-grouped selection

Use [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) with shuffled patient groups and seed 42. The splitter tries to preserve class proportions while keeping patients intact; class balance and equal fold sizes are not guaranteed. Try five folds first, decreasing only if both classes cannot occur in each fitting/validation side. Never substitute beat-wise CV. All five folds are feasible here, with validation patient counts **6, 8, 8, 7, 7**. Validation rows partition the training set once and every patient appears in exactly one validation fold.

The primary selection score is the **unweighted arithmetic mean of fold abnormal-class F1**. Mean balanced accuracy and then average precision break ties; model name breaks an exact numerical tie. The dummy is a reference rather than a candidate. Fold standard deviations use the sample convention; they describe fold variation, not confidence intervals. No nested hyperparameter search, threshold optimization or test-score selection occurs. Save the CV decision before computing held-out predictions. Refit all four fixed candidates plus the dummy on the complete training data and report all held-out results without changing that decision.

The classifier's default `predict` rule is retained (binary argmax of class probabilities, equivalent to 0.5 except ties). Test curves show ranking across thresholds descriptively; no operating threshold is selected from them. Weighted probabilities are not guaranteed calibrated clinical probabilities.

### Metrics and denominators

For abnormal=1, `TP` is correctly classified abnormal, `FN` abnormal predicted N, `FP` N predicted abnormal, and `TN` correctly classified N. Confusion matrices use true rows and predicted columns in order `[0,1]`: `[[TN,FP],[FN,TP]]`.

- Accuracy: `(TP+TN)/(TP+TN+FP+FN)`.
- Precision: `TP/(TP+FP)`.
- Sensitivity/recall: `TP/(TP+FN)`.
- Specificity: `TN/(TN+FP)`.
- Balanced accuracy: `(sensitivity+specificity)/2`.
- Abnormal F1: `2TP/(2TP+FP+FN)`.
- Macro F1: arithmetic mean of the two class-specific F1 scores, with both classes explicitly specified.
- AUROC: area under sensitivity versus false-positive rate as the score threshold varies; equivalently the probability an abnormal score ranks above a normal score, counting ties as half.
- Average precision (AP): `sum_k (R_k-R_(k-1))*P_k` over descending score thresholds. It is not trapezoidal PR area; its baseline depends on abnormal prevalence.

Precision/F1 use zero when the relevant positive prediction denominator is empty. Patient-level sensitivity or specificity is missing if the corresponding true class is absent. Balanced accuracy, AUROC and AP are also missing for single-true-class patients in this report. Such undefined entries are not converted to perfect scores. An all-normal patient's abnormal F1 is reported as zero under the fixed two-class convention and must be interpreted with its class counts. Per-patient rows are descriptive; pooled beat metrics weight high-volume patients more heavily.

For each expert annotation symbol, `binary_target_recall = correctly classified rows of that symbol / eligible test rows of that symbol`. For N this is specificity; for an abnormal symbol it is sensitivity. It does not mean that the classifier identifies the specific arrhythmia subtype. Missing symbols receive no fabricated recall. Very small denominators must be read alongside counts.

All classification denominators are **matched, included annotation types with complete feature windows**, not every expert heartbeat or detected event in a recording. Detection/retention coverage is copied separately from Milestone 5. The full eligible cohort retains 74585/74790 N and 25812/26393 selected abnormal expert beats; that selection bias is not corrected by classification. Missed/excluded events are outside this classifier experiment, not assumed correct negatives.

### Persistence and timing

Joblib stores each complete schema-check/imputation/scaling/classifier pipeline and a separate selected pipeline. Metadata records ordered features, parameters, Python/dependency versions, split hashes, selection source, scores and model-file hashes. Reloaded class predictions must match exactly; parallel tree probability accumulation is checked with absolute tolerance `1e-14` and zero relative tolerance because summation order can change at machine precision. Joblib files are trusted local artifacts and should not be loaded from untrusted sources; compatibility requires the recorded software environment.

Training times measure fitting only, excluding loading/CV/plotting; CV rows retain fold fit times separately. Inference times measure both `predict` and `predict_proba` on the entire evaluation table, excluding ECG processing. These are single-run wall-clock measurements, not repeat benchmarks, real-time guarantees or per-beat end-to-end latency estimates. See README and PROGRESS for the actual numerical experiment.

### Actual baseline experiment and its failures

All **317 tests passed in 12.66 seconds**, including all 275 earlier tests. The training-only smoke used 2859 rows from all 36 training patients, three grouped folds and five trees. The full experiment used all existing rows with five folds; no complete ECG processing or dataset regeneration was performed.

| Configuration | Training CV F1 mean ± SD | CV balanced accuracy | CV AP | Held-out F1 | Held-out AUROC | Held-out AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic unweighted: selected** | **0.576256 ± 0.134002** | **0.725489** | **0.665760** | **0.638138** | **0.869082** | **0.786450** |
| Logistic balanced | 0.535178 ± 0.070408 | 0.707401 | 0.647388 | 0.632625 | 0.860918 | 0.787203 |
| Forest unweighted | 0.484170 ± 0.124412 | 0.665205 | 0.514425 | 0.514425 | 0.811992 | 0.697702 |
| Forest balanced | 0.482574 ± 0.122423 | 0.667884 | 0.528618 | 0.577275 | 0.841466 | 0.725302 |
| Majority dummy | 0 ± 0 | 0.500000 | 0.244974 | 0 | 0.500000 | 0.299612 |

The selected model's true-row/predicted-column confusion matrix is `[[14625,1603],[2938,4004]]`. Therefore accuracy is `(14625+4004)/23170 = 0.804014`, sensitivity `4004/6942 = 0.576779`, specificity `14625/16228 = 0.901220`, precision `4004/(4004+1603) = 0.714107`, balanced accuracy **0.739000** and macro F1 **0.751877**. The dummy already achieves **0.700388** accuracy, demonstrating why accuracy alone is inadequate.

Pooled performance conceals large patient differences. Patient 212 has only **10/1825** abnormal beats correctly classified (sensitivity **0.005479**, F1 **0.010899**); patient 234 has **3/53**, sensitivity **0.056604**. Conditional on annotation type, R has **104/2222 = 0.046805** binary recall, whereas V has **2732/2867 = 0.952912**. J has **0/50**, S **0/2**, a **0/2**, and j **0/1**. These observed failures are reported without subsequent feature/model/threshold changes. They demonstrate limited generalization rather than clinical validation. Patient 232 contains only abnormal examples; its absent-class metrics remain undefined.

Weighting increases selected-abnormal sensitivity for LR in this particular holdout but reduces precision, specificity and F1. A better secondary test metric in a different configuration does not override the CV selection. Fold standard deviation is substantial, and a single nine-patient holdout cannot establish robust population performance. No beat-independent confidence intervals are claimed; correlated beats would make that assumption inappropriate.

Full-run time was **60.682 seconds**, including CV, persistence checks, plotting and output. Final LR fit/predict-plus-probability times were **0.345/0.016 seconds**; no per-patient speed or clinical real-time claim follows. All 23170 predictions, six saved models, fold coverage, preprocessing statistics, 45 patient metric rows, 45 symbol rows and seven PNGs were independently checked. This remains offline classification of eligible matched windows, not prospective cardiovascular risk estimation or medical diagnosis.

## Milestone 7: integrated local research dashboard

### Architecture and sample alignment

`app.py` provides presentation and session controls; `src/inference.py` provides local CSV parsing, cached-record access, orchestration, compatibility checks and prediction. All existing filter, quality, detector, segmenter, feature and RR variability engines remain unchanged. No model is refitted and no cohort is regenerated. The local launch command is:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The implemented data path is acquisition from cached MIT-BIH or CSV → full-record filtration → R-peak detection → complete-window segmentation → 21-feature extraction → saved ML Pipeline → descriptive presentation. Evaluation panels read existing artifacts. These are offline operations: zero-phase filtering, next RR and complete post-peak windows require future samples. The dashboard is not a continuous real-time monitor.

The sample grid is preserved throughout. For sample index `n`, displayed time is `n/fs`; segment relative time is `(n-R)/fs`. Selecting `[a,b)` seconds only selects original indices `[floor(a*fs), floor(b*fs))` from the completed result. It never refilters the selected interval, so display controls do not introduce new artificial filter boundaries or change the full-record RR context. For a large interval, a display stride `ceil(display_samples/6000)` limits browser payload; full-resolution samples and original peak markers still supply analysis/features. A narrow interval is preferable for waveform interpretation because display subsampling can hide detail.

Filtering is applied once by ECGFilterEngine. Detection explicitly uses `input_kind="filtered", filter_raw=False`; NeuroKit's internal detection smoothing is not a second call to ECG cleaning. Default segmentation is `[R-200 ms, R+400 ms)`, and feature extraction receives all full-record peaks plus aligned complete segments. Boundary windows are counted and skipped; missing temporal measurements are left for the fitted imputer. Full-record Welch PSD uses the existing Hann-window/detrending settings and amplitude-unit-squared per Hz. It is not the spectrum of just the selected time view.

### Input provenance and model compatibility

Cached originals use the existing integrity-checked MLII loader. Record 114's reversed lead ordering is handled by name; 102/104 lack MLII and are refused. The app never downloads data. CSV input specifies a header flag, initial rows to skip, one amplitude column, uniform sampling frequency, lead and units. Parsing preserves missing rows, rejects invalid/nonfinite samples and never interpolates. The interactive cap is 20 MiB and 2000000 samples. CSV timing regularity and physical calibration cannot be established merely from a declared sampling frequency.

The feature engine can numerically analyze other sampling frequencies or amplitude units, but its output is not automatically compatible with this trained model. Discrete energy `sum(x[n]^2)` depends on amplitude scaling and sample count, and morphology changes with lead and preprocessing. Therefore classification requires **MLII, 360 Hz, mV, confirmed raw unfiltered input, default 0.5–40 Hz filtering, notch off and original 200/400 ms windows**. The original fixed QRS-energy/local-RR feature settings are retained. No resampling, amplitude calibration, lead conversion or polarity inference is attempted. CSV provenance is explicitly user-declared, not independently validated; different devices still require external validation.

The optional 50/60 Hz notch remains useful for analysis when environmental mains interference is possible despite DC power. It changes preprocessing relative to the training experiment and therefore blocks this saved classifier. Fewer than two detected peaks or no complete windows also blocks scoring. Signal-quality flags are engineering warnings rather than clinical acceptance tests. ADC clipping remains unknown unless limits are supplied in the current amplitude units. No artifact correction or clinical NN annotation is inferred from those flags or predictions.

Before deserializing the trusted local model, check metadata for the full-run selected unweighted Logistic Regression, exact ordered feature list, saved SHA-256 and package versions. The persisted schema guard, median imputer, StandardScaler and classifier are used unchanged. Identifiers and all other metadata are excluded from predictive inputs. For each feature vector, the same standardized logistic function produces the abnormal score; neither median nor scaler is fitted on uploaded data.

`p(selected abnormal | features)` is an uncalibrated classifier score under this research cohort. It is not `p(future cardiovascular disease | patient)` and is not a diagnostic conclusion. N-like predictions do not establish a healthy patient. The dashboard provides no medical advice or treatment recommendations.

### Retrospective eligibility versus new-record inference

Saved classifier evaluation includes only detected, matched, permitted annotation symbols with complete windows. New-record inference has no adjudicated beat labels; the dashboard scores complete detections without annotation gating, including events that might later prove paced, unknown or unmatched. Counts distinguish detected, segmented, classified and remaining unclassified detections; boundary and compatibility reasons are displayed. This is not a claim to automatically recognize or reject excluded arrhythmias.

On held-out record **106**, the dashboard produced **2040 detections / 2040 complete segments / 2040 predictions**. All **2026** rows present in the saved eligible test experiment had exactly matching classes and scores within `1e-14`. The additional 14 detections do not have the same retrospective eligibility guarantee. Their existence cannot be counted as improved end-to-end accuracy or coverage. This check validates pipeline consistency, not external clinical performance.

RR panels call the existing recording-level variability module with unvalidated detected intervals. They show SDRR/pRR50 rather than asserting NN-based SDNN/pNN50. Minimum-duration/contiguity flags and missing values remain visible. No individual heartbeat supplies a clinical HRV conclusion; fixed QRS-region energy is not measured clinical QRS duration.

### Caching, privacy and failure handling

Streamlit reruns presentation on widget changes. Public cached-record analyses use bounded `st.cache_data(max_entries=2)`; saved result tables use a separate bounded cache. Source-file timestamps/sizes participate in cache keys. Trusted fitted models use `st.cache_resource(max_entries=1)` with model/metadata stamps. Expensive full-record work occurs only on Analyze ECG, not inside hidden tabs or interval changes. The last completed source/settings remain explicit when controls are edited.

Uploaded samples, features and predictions are kept in per-session memory, never the shared data cache or disk. No code sends patient data to an external service. The default server binds to localhost and telemetry is disabled. Clearing analysis removes completed arrays/predictions; removing the uploader item clears its file buffer. Session state is not a persistent medical record store; multi-user authorization, production security and clinical governance are outside scope.

Missing models, cache files or experiment artifacts produce visible messages and leave unrelated views usable. Invalid CSV, short recordings, no/one peak, incomplete boundaries and incompatible settings are handled without a diagnostic substitute or fabricated measurement. Saved experimental panels derive negative counts from artifact contents: SNR declines in **9/24** noisy cases per order, R-peak F1 declines in **14/24**, patient 212 sensitivity is **0.55%**, R-symbol recall **4.68%**, and abnormal retention is **97.7987%** versus N **99.7259%**. They are separate experiments/denominators, not a combined performance claim.

### Verification and proposed scope

All **364 tests passed** (317 existing plus 47 new; final runtime in PROGRESS). Tests cover prediction equality to the saved Pipeline, input/processing compatibility, CSV headers/columns/missing rows, model hash/environment checks, original lead selection, grid alignment, no double preprocessing, short/flat/insufficient detections, session clearing, all workspaces and missing artifacts. Runtime verification additionally exercised eight live local agent interactions and browser previews at desktop and 430-pixel width; the mobile body width equaled its viewport width. No dataset regeneration or saved-model refitting was performed.

Adaptive preprocessing, explainable AI, agentic orchestration, personalized prospective cardiovascular risk and reinforcement learning are shown separately as **proposed, not implemented**. No SHAP or future-risk inference is included. This milestone integrates the existing research experiment and exposes its failures; it does not expand clinical validity.

## Semester VIII · external validation design

An external cohort needs independent **people** and defensible acquisition provenance. Several recordings or channel views can belong to the same person. Pool them under a single documented patient ID. The MIT-BIH holdout remains an internal patient-separated evaluation. Its patients, alternative channels and the noisy derivatives of records 118/119 cannot establish external performance. A separate institution or collection period can support independence when the release provenance is clear. Score-blind eligibility uses acquisition, annotation and identity evidence.

Preserve the raw MLII electrode configuration, native 360 Hz clock and calibrated mV. WFDB decoding applies `mV = (digital − baseline) / gain` to each original sample. The original model then receives outputs from the shared zero-phase 0.5–40 Hz filter with notch disabled and the standard detector and 200/400 ms window. Resampling would change the sample grid and amplitude-derived quantities could shift under a different lead or polarity. The frozen model uses its 21 known features, existing training-median imputer, training scaler and default `predict` rule.

Map annotations by their documented **meaning**. A source symbol can map to N or a selected abnormal category only if its definition supports equivalence. A documented paced, unknown or otherwise unmappable beat is still a beat for detection. Non-beat annotations stay out of matching. Unresolved codes block scoring of the corresponding record because their role in matching cannot be established. For example, a source that merges supraventricular ectopy into its normal label cannot use that merged code as a verified equivalent of project N. [Project annotation definitions](https://physionet.org/static/lightwave/doc/annotations.html) · [AHA annotation conventions](https://physionet.org/content/ahadb/1.0.0/)

At 360 Hz, the inclusive 150 ms tolerance allows an absolute offset of at most 54 samples. The shared chronological matcher repeatedly selects the earliest feasible pair. Matching precedes label exclusions, so a paced beat can consume a detection that would otherwise fall within tolerance of an adjacent eligible annotation. Exported expert rows retain the original annotation index, sample and stage. Exported detection rows preserve unmatched detections and score availability. An unmatched detection can therefore have a positive model score with no verified label.

| Endpoint | Numerator | Denominator |
| --- | --- | --- |
| Expert beat detection coverage | Matched expert beats | All documented expert beats |
| Detection precision | Matched detections | All detections |
| Complete-window retention | Mapped expert beats with matched complete windows | All mapped expert beats |
| Scored retention | Mapped expert beats with matched, scored windows | All mapped expert beats |
| Conditional sensitivity | True positive abnormal predictions | All scored eligible abnormal beats, TP + FN |
| Conditional specificity | True negative normal predictions | All scored eligible N beats, TN + FP |
| End-to-end abnormal capture | True positive abnormal predictions | All mapped abnormal expert beats, including detector misses and unscored windows |

Abnormal F1 is `2TP / (2TP + FP + FN)`. Macro F1 averages the abnormal and normal class F1 values. AUROC and average precision use the scores from matched eligible windows and report normal and abnormal support. The existing convention sets precision and F1 to zero when their denominators are zero in a nonempty scored set. Single-class sensitivity or specificity can be undefined, as can balanced accuracy, AUROC and AP. An empty scored set has undefined conditional rates. Blank CSV cells and JSON nulls represent undefined estimates.

The protocol pools all included patient clusters for primary point estimates and reports patient and original-symbol tables. The patient-cluster bootstrap draws the original number of distinct patients with replacement and includes all records and beats each time a patient is drawn. Recompute pooled estimates in each of 1,000 replicates with seed 824. The 2.5th and 97.5th percentiles of valid estimates give the interval. For each endpoint, require at least five distinct patients supporting each relevant true class and at least 80% valid replicates. Report valid counts and reasons for absent intervals. Beats from the same person are correlated, so a beat bootstrap would distort uncertainty. Even a supported interval reflects this cohort and its selection process.

Patient 212 and pooled R share 1,815 false negatives. Every R beat in the two contributing held-out patients reached the classifier under the original matcher and windowing. This points to the classifier stage for these observed errors. The 212 replay matched all saved rows and showed one incomplete normal window. Related failures should not be treated as two independent samples. The feature and score differences are hypotheses given small positive support and possible patient-level factors. [Milestone 8 findings](results/external_validation/FINDINGS.md)

## Milestone 14 · Cumulative incidence of ADHF hospitalization

The unit is a patient at Visit 5. The target is the probability of a first qualifying ADHF hospitalization by day 365 in the presence of all-cause death. An early censor ends information about both outcomes. A competing death ends the opportunity for a later ADHF admission. The model uses audited observed days and states directly. Unresolved outcomes, absent surveillance and baseline exclusions stay visible in the partition audit. The estimated model population consists of analyzable timelines.

Reserve whole clinical sites before fitting and retain one baseline per patient. The split is based on site membership from the reviewed cohort release. Site is for assignment only. The model transforms the seven baseline measurements with medians and scaling statistics from development patients. The Aalen–Johansen constant comparator is also estimated in development. Let `Y(t)` be the start-of-day risk set and `dA(t)`, `dD(t)` the two types of observed event. The day-365 estimate sums `S(t−) × dA(t)/Y(t)` over days, updating `S` by `1 − (dA(t)+dD(t))/Y(t)` at each day. [Aalen and Johansen](https://www.math.ku.dk/bibliotek/arkivet/preprints-fra-ims/1977/preprint_1977_-_no_6_aalen__odd__johansen__s_ren_-_an_empirical_transition_matrix_for_non-homogeneous---.pdf)

The model divides days 1–365 into four prespecified intervals. Each patient contributes time at risk up to their observed stopping day. An event at day 90 belongs to the first interval, while an event at day 91 belongs to the second. Two ridge-regularized exposure-weighted Poisson models estimate annualized ADHF and death rates `λA` and `λD`. With an interval length `Δ` in 365-day units, the increment to ADHF risk is `S(start) × λA/(λA+λD) × [1−exp(−(λA+λD)Δ)]`. Next-interval survival is `S(start) × exp(−(λA+λD)Δ)`. A zero combined rate contributes zero event mass. This construction keeps death in the probability calculation for ADHF.

At evaluation, estimate censoring survival `G` on the held-out timelines with reverse Kaplan–Meier. Count observed outcomes before same-day censoring because surveillance is inclusive through that day. Weight observed ADHF or competing death by `1/G(t−)` and confirmed event-free day-365 outcomes by `1/G(365)`. Early-censored patients inform `G` and receive zero error weight. The day-365 Brier score is the sum of weighted squared errors divided by all analyzable evaluation patients. The weighted AUROC ranks observed ADHF above known non-ADHF by day 365, including competing deaths in the controls. This assumes marginally independent censoring and adequate censoring survival. [Graf et al., prediction error under censoring](https://doi.org/10.1002/%28SICI%291097-0258%2819990915/30%2918%3A17/18%3C2529%3A%3AAID-SIM274%3E3.0.CO%3B2-5) · [Blanche et al., competing-risk AUROC](https://onlinelibrary.wiley.com/doi/10.1002/sim.5958)

Compare the average prediction with observed Aalen–Johansen incidence overall and in bins with cut points from development predictions. The software records sparse or unevaluable bins explicitly. The paired bootstrap resamples evaluation patients, recomputes censoring weights and keeps the original fitted models fixed. Its intervals quantify evaluation-sample uncertainty within the chosen sites. The preset support floors are implementation feasibility criteria. Clinical interpretation requires real audited outcome data and independent validation.

## Waveform CNN, local explanations and offline filter policy

The CNN takes the same 216-sample detected heartbeat windows used by the feature pipeline. Fitting uses binary cross-entropy on logits with a global mean and standard deviation learned from each fitting partition. The decision is sigmoid(logit) > 0.5. Five patient-grouped folds compare mean abnormal F1 before the fixed holdout is scored.

For region occlusion, replace 18 samples at a time with the training mean and report original score minus masked score. A positive difference means replacement reduced that beat's abnormal score. Effects depend on the chosen replacement and region width and are model behavior under perturbation. For Logistic Regression, the signed contribution is the fitted coefficient times the imputed and standardized feature. Contributions plus the intercept reconstruct the logit.

The local agent routes validated ECG through fixed tools, logs each step and applies an explicit input/flatline abstention rule. The RL experiment is separate. Its state combines the current five-second waveform difference energy bin and the previous filter order. Actions are 2, 4 or 6. The reward is negative log(1 + window MSE) minus 0.05 for a switch. Full-record filter outputs are precomputed to avoid cropping artifacts. Each direction trains on variants from one NST source and evaluates on variants of the other. The experiment measures offline waveform reconstruction and switching, with only two underlying ECGs. It does not measure live filtering, detection or classification gains.

## Milestone 10 ? Signal-adaptive filter selection

The policy uses Welch power fractions of the whole observed signal. Power strictly between 0 and 0.5 Hz above or equal to 30% of total triggers a 0.75 Hz high-pass cutoff. Broadband power at or above 45 Hz of at least 18% triggers a 30 Hz low-pass cutoff. A strong narrow 50/60 Hz line is counted separately and enables a notch only with explicit permission. The benchmark filters entire recordings, then compares waveform error and matched R peaks on NST noisy intervals. This is a fixed-rule, offline experiment on two original NST sources.

## Milestone 11 ? End-to-end comparison with a frozen CNN

Run both filters on each complete original recording, detect peaks independently and match each branch to the same expert events at 150 ms. Score the complete 216-sample windows using the same saved CNN, training normalization and 0.5 decision threshold. Conditional sensitivity divides true positives by scored eligible abnormal beats. End-to-end capture divides the same numerator by all eligible abnormal expert beats, including unmatched and unscored events. An unmatched positive detection is tracked separately from a scored expert normal beat flagged abnormal. The common-window analysis intersects expert IDs, since peak sample locations can move with filtering. This is a historical compatibility experiment. The secondary replay overlays the Milestone 10 synthetic sinusoidal profile (0.25 Hz, 0.65 mV peak) on the same original recordings, preserving expert annotation positions.

## Milestones 12?13 ? Patient outcome, censoring and temporal availability

The anchor is the end of the Visit 5 day. With admission day a and index day i, an adjudicated qualifying hospitalization is within the horizon when 0 < a ? i ? 365 and a is within documented outcome surveillance. The eventual modeling estimand is the cumulative incidence of ADHF hospitalization by day 365 with death as a competing event. A patient followed for only 200 days without an event has unknown one-year status. Death on day 200 is recorded as a distinct competing event if HF surveillance covers that day. If event and death share a day and the order is unknown, the audit retains an indeterminate status. A convenience binary field is emitted only for observed ADHF and documented full event-free follow-up. Dropping all other statuses would change the modeled population.

Baseline measurements must be acquired within 30 days through the index day and available by the index. The auditor selects the latest qualifying measurement per patient and feature and saves feature-missingness counts. Cohort identity, eligibility, time and outcomes are kept as audit fields. Optional baseline ECG inventory checks patient linkage and availability before considering waveform compatibility. Future modeling must fit preprocessing on training patients and evaluate censoring-aware risk at the locked horizon. [Field contract](results/longitudinal/INPUT_CONTRACT.md)

## Milestone 15 · Measuring the added value of baseline ECG

The clinical and augmented models share the same patient eligibility, outcome definitions, development sites, held-out sites and competing-risk estimator. The augmented model adds ECG ventricular rate, PR duration, global QRS duration and uncorrected QT duration from one verified automated report. Train-fitted imputation covers missing PR and QT. Rate and QRS are required to route a patient to the ECG model. Raw QT and the measured rate enter separately, which preserves their source definitions. Overlapping information between clinical heart rate and ECG rate may limit their incremental contribution.

Acquisition and availability are separate timestamps. The Visit 5 field protocol describes a local automated report and central coding that can arrive weeks later. The analysis includes a report only when the measurements and accepted quality status are documented as available by the index. Reports must link to the same approved participant, with acquisition at most 30 days before index. If multiple qualify, the selection rule compares acquisition day, availability day and record ID, in that order. Neither follow-up nor ECG values determine which eligible report is selected. [ARIC Visit 5 ECG manual](https://aric.cscc.unc.edu/aric9/sites/default/files/public/visitdocuments/v5/Manual%205%20ECG.pdf#page=3) · [Field procedures on timing](https://aric.cscc.unc.edu/aric9/sites/default/files/public/visitdocuments/v5/Manual%202%20Home%20and%20Field%20Center%20Procedures.pdf#page=47)

For the paired comparison, restrict **both** fits to the same usable-ECG development patients and evaluate them on the same usable-ECG held-out patients. Then calculate `ΔAUC = AUC(clinical + ECG) − AUC(clinical)` and `ΔBrier = Brier(clinical + ECG) − Brier(clinical)`. A positive ΔAUC or a negative ΔBrier favors augmentation on that measure. Both predictions use the same evaluation outcomes and censoring weights. In every bootstrap replicate draw evaluation patients once and apply that draw to both models. The differences and intervals are conditional on the fitted models and the specified sites.

The held-out population with usable ECG may have a different mix of outcomes than patients with unusable or absent ECG. The secondary analysis covers **all analyzable held-out patients** and reports the frozen full clinical model alongside two routed policies. Each policy uses its corresponding subset-trained model where ECG is usable and the exact original clinical estimate elsewhere. The routed-policy contrast measures the incremental feature effect under observed coverage. The comparison with the original full clinical model also reflects which patients were used during fitting. Interpret paired and routed results with their own cohort sizes, calibration and source coverage. [Frozen analysis plan](results/longitudinal/ecg_augmentation/analysis_plan.json)

## Public-data pathway ? Estimating the risk of documented HF hospitalization

Patients with identical ECG beat labels can have different long-term risks. The NHEFS analysis adds six baseline inputs: age, recorded sex, sitting systolic and diastolic blood pressure, pulse, and current cigarette use. Baseline is the NHANES I exam date. The target is a hospital stay with ICD-9-CM code 428 in one of ten diagnosis fields. An admission must occur after baseline and within documented observation. Death before admission prevents the event from occurring later. A living participant whose observation ends early contributes person-time until censoring. The analysis deduplicates admissions on patient and date and excludes unresolved ordering between event and death.

The clinical model uses two L2-regularized, piecewise-exponential cause-specific regressions. For each outcome, the model learns a baseline rate for each time interval and multiplies it by exp(??z), where z is the participant?s transformed clinical feature vector. Median imputation and scaling are fitted on development participants. For interval duration ?, let ?_H be the admission hazard and ?_D the death hazard. The probability of an admission in the interval, conditional on remaining event-free at its start, is ?_H / (?_H + ?_D) ? [1 ? exp(?(?_H + ?_D)?)]. Multiply by survival to the interval start and sum over intervals for the 3,650-day cumulative incidence.

The earlier exam years supply all development participants and the later exam years supply all evaluation participants. Aalen?Johansen estimates observed incidence while accounting for competing death. Inverse-probability-of-censoring weights allow discrimination and prediction error to be assessed despite incomplete observation, subject to the censoring assumptions. Time-dependent AUROC measures how well scores rank future admissions. The Brier score measures weighted squared prediction error. Its constant comparator uses the development cohort?s cumulative incidence as every patient?s prediction. Calibration compares estimated and observed absolute probabilities using score bins defined on development data. The historical analysis found materially worse calibration in the highest score group than the overall average would suggest. [Study results and limitations](results/longitudinal/nhefs/FINDINGS.md)

## Milestone 16 - Calibrating the 10-year probability

Discrimination describes whether the model orders participants by their future risk. Calibration describes whether, among patients with similar estimated risk, the observed incidence agrees with that estimate. The NHEFS baseline's overall average was close to the observed incidence even though the low-score group was overestimated and the high-score group was underestimated.

Let p be the original cumulative incidence estimate at 3,650 days. The single recalibration model maps it to `expit(a + b * logit(p))`, where `logit(p) = log(p / (1 - p))` and `expit(x) = 1 / (1 + exp(-x))`. A positive slope b preserves rank order. A slope above one stretches the spread of log-odds estimates. This correction applies at the specified horizon. Probability trajectories across other horizons would require a separate method and evaluation.

Five stratified development folds each fit their own medians, scaling and cause-specific hazard models. Each development participant supplies one out-of-fold probability from a model that excluded that participant. Weighted binary log loss fits a and b on these predictions. The outcome is known positive for a qualifying admission by the horizon, known negative for competing death or observed event-free completion, and unknown for early censoring. The latter gets zero weight. Inverse-probability-of-censoring weights account for the remaining known outcomes subject to the pooled censoring assumptions. [IPCW calibration methods](https://doi.org/10.1002/sim.10094)

On the historical evaluation sample, both sets of predictions share the original development-defined risk groups. Aalen-Johansen estimates each group's observed incidence. The paired Brier comparison uses the same participants and censoring weights for both models, so the signed difference is recalibrated minus original. Patient bootstraps resample both scores together and recalculate evaluation censoring weights. The intervals describe uncertainty conditional on the fitted baseline and mapping. [Calibration bins](results/longitudinal/nhefs/recalibration/calibration_bins.csv) | [Evaluation metrics](results/longitudinal/nhefs/recalibration/metrics.json)

## Milestone 17 - Auditing baseline ECG coverage

The audit joins the later NHANES I ECG measurements to tape 4140 and the NHEFS timeline via the same survey sequence number. It checks that the ECG tape's exam date matches the NHEFS baseline exam date. ECG coverage equals the number of linked participants who meet the 12-lead and required-field rules divided by the number of participants with a determinate 3,650-day outcome state. Right-censored participants remain in the denominator because early loss of follow-up is itself a known outcome state. A same-day event and death without known ordering is indeterminate.

An exam date establishes when the ECG was recorded. An exam-day prediction also requires measurements available by that date. CDC documents later semiautomated processing of the sequential 12-lead recordings. These recordings used 500 samples per second and 2.5 seconds per lead. The structured file reports ECG rate in beats per minute and PR, QRS and QT intervals in milliseconds. Code `888` marks an unavailable value. [CDC ECG documentation](https://wwwn.cdc.gov/nchs/data/nhanes1/nh1ecg.pdf)

For a paired comparison, fit both models on the same development participants and evaluate on the same later-exam patients. The incremental Brier score is `Brier(clinical + ECG) - Brier(clinical)`, so a negative change means lower weighted prediction error. Each paired bootstrap draws one set of evaluation patients and uses it for both models, recomputing censoring weights for that draw. This isolates the comparison from differences in patient coverage, follow-up and outcome mix. [Analysis plan](results/longitudinal/nhefs/ecg_augmentation/analysis_plan.json)

## Milestone 18 - How to evaluate a frozen model in another cohort

Apply the original checkpoint's transformations and the original logistic probability mapping to the same external patient rows. Use the original NHEFS development thresholds to form groups from the unadjusted scores. Within each group, compare the two average predictions with a single observed Aalen–Johansen cumulative incidence. Using the same groups lets you see how the mapping changes estimated absolute risk for the same patients.

Calibration in the large is `mean(predicted probability) - observed cumulative incidence`. A positive gap indicates overprediction. The paired Brier difference is the mapped score's error minus the original score's error. Each bootstrap draw uses the same patients for both versions and recomputes censoring weights. These intervals describe uncertainty for the evaluated population conditional on both frozen versions. Center and patient subgroup results describe transport to those observed groups. A future model update requires separate evaluation data. [Independent validation plan](results/longitudinal/nhefs/independent_validation/analysis_plan.json)
