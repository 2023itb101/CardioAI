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

The default 0.5–40 Hz passband is for rhythm analysis. It can distort ST segments, slow morphology and high-frequency details; neither clinical diagnostic fidelity nor future cardiovascular risk prediction is established. Synthetic tests establish numerical behavior, not performance on patients. MIT-BIH Arrhythmia and Noise Stress Test validation remains a later milestone, with locally cached data and patient-level separation before any learned model evaluation. Sensor specifications, sampling accuracy, ADC limits and units are unconfirmed. No later milestone algorithms are implemented here.
