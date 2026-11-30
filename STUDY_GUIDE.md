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

All 122941 detected peaks produced complete windows in this run, with zero actual boundary skips; separate boundary tests verify that incomplete windows are correctly skipped. The benchmark saved 872 metric rows, 56 runs and 88 PNGs. Final test results and independent artifact verification are recorded in `PROGRESS.md`. Only two underlying reference ECGs and primarily electrode-motion contamination are represented. This is a descriptive development experiment, not independent clinical validation. No feature extraction, machine learning, risk prediction or Semester 2 techniques are implemented.
