"""Interval-aware engineering evaluation using the existing ECGFilterEngine."""

import numpy as np
from scipy import signal

from .preprocessing import ECGFilterEngine, positive_number, validate_signal
from .signal_quality import reference_metrics


class OrderComparisonFilter(ECGFilterEngine):
    """Benchmark adapter changing only SOS design for orders 2/6.

    Reuse the working engine's validation, filtering, timing and PSD. Its
    fourth-order default remains unchanged; no production module is rewritten.
    Order means the single-pass order of EACH high/low-pass stage.
    """

    def __init__(self, sampling_frequency, order=4, **kwargs):
        if isinstance(order, bool) or order not in (2, 4, 6):
            raise ValueError("Comparison order must be 2, 4 or 6.")
        super().__init__(sampling_frequency=sampling_frequency, **kwargs)
        self.order = order
        if order != 4:
            sections = [signal.butter(order, self.highpass_cutoff, btype="highpass",
                                      fs=self.sampling_frequency, output="sos"),
                        signal.butter(order, self.lowpass_cutoff, btype="lowpass",
                                      fs=self.sampling_frequency, output="sos")]
            if self.notch_frequency is not None:
                sections.append(self.sos[-1:])
            self.sos = np.vstack(sections)
            self.padlen = 3 * (2 * len(self.sos) + 1)
            self.minimum_samples = self.padlen + 1


def evaluation_intervals(sample_count, sampling_frequency):
    """Half-open sample intervals: initial 300 s clean, then 120 s on/off.

    Keep the last partial interval. No transition trimming: real transitions
    remain part of the task. Filtering must happen before using these slices.
    """
    fs = positive_number(sampling_frequency, "Sampling frequency")
    if isinstance(sample_count, bool) or not isinstance(sample_count, (int, np.integer)) or sample_count < 2:
        raise ValueError("Sample count must be an integer >= 2.")
    if not float(fs * 120).is_integer() or not float(fs * 300).is_integer():
        raise ValueError("Protocol boundaries must fall on integer samples.")
    learning_end = min(sample_count, int(300 * fs))
    intervals = [{"interval_index": 0, "interval_type": "learning_noise_free", "start_sample": 0,
                  "stop_sample": learning_end}]
    start = learning_end
    index = 1
    while start < sample_count:
        stop = min(start + int(120 * fs), sample_count)
        intervals.append({"interval_index": index,
                          "interval_type": "noisy" if index % 2 else "noise_free",
                          "start_sample": start, "stop_sample": stop})
        start, index = stop, index + 1
    return intervals


def comparison_metrics(reference, observed, filtered):
    """Absolute-reference and separately labelled mean-centered metrics.

    Absolute metrics retain remaining DC/drift and reference baseline. Centered
    metrics remove a separate mean from each evaluated array; these are secondary
    diagnostics, not a reproduction of PhysioNet's nominal SNR calibration.
    """
    reference = validate_signal(reference)
    observed = validate_signal(observed)
    filtered = validate_signal(filtered)
    if reference.shape != observed.shape or reference.shape != filtered.shape:
        raise ValueError("All compared signals must have the same length.")
    values = {}
    for prefix, clean, raw, output in (
        ("", reference, observed, filtered),
        ("centered_", reference - reference.mean(), observed - observed.mean(), filtered - filtered.mean()),
    ):
        before = reference_metrics(clean, raw)
        after = reference_metrics(clean, output)
        values.update({prefix + "input_snr_db": before["snr_db"],
                       prefix + "output_snr_db": after["snr_db"],
                       prefix + "snr_improvement_db": after["snr_db"] - before["snr_db"],
                       prefix + "input_rmse_mv": before["rmse"],
                       prefix + "output_rmse_mv": after["rmse"],
                       prefix + "input_pearson": before["pearson_correlation"],
                       prefix + "output_pearson": after["pearson_correlation"]})
    return values


def evaluate_recording(reference, observed, engine):
    """Filter entire recordings first; return interval and pooled-type results.

    Pooled metrics are recomputed from all selected samples, never averages of
    interval dB scores. Wall time is for the complete record, repeated per row.
    A clean-reference control quantifies distortion with the same engine.
    """
    reference = validate_signal(reference)
    observed = validate_signal(observed)
    if reference.shape != observed.shape:
        raise ValueError("Reference/observed lengths differ.")
    result = engine.filter(observed)
    clean_result = engine.filter(reference)
    intervals = evaluation_intervals(len(reference), engine.sampling_frequency)
    rows, controls = [], []

    def measure(indices, info):
        if len(reference[indices]) < 2:
            raise ValueError("An evaluation interval has fewer than two samples.")
        rows.append({**info, **comparison_metrics(reference[indices], observed[indices], result.filtered[indices]),
                     "processing_seconds_full_recording": result.processing_seconds})
        controls.append({**info, **comparison_metrics(reference[indices], reference[indices], clean_result.filtered[indices]),
                         "processing_seconds_full_recording": clean_result.processing_seconds})

    for interval in intervals:
        measure(slice(interval["start_sample"], interval["stop_sample"]), {**interval, "scope": "interval",
                "evaluated_samples": interval["stop_sample"] - interval["start_sample"]})
    for kind in ("learning_noise_free", "noisy", "noise_free"):
        mask = np.zeros(len(reference), dtype=bool)
        for interval in intervals:
            if interval["interval_type"] == kind:
                mask[interval["start_sample"]:interval["stop_sample"]] = True
        if mask.any():
            measure(mask, {"scope": "pooled", "interval_index": None, "interval_type": kind,
                           "start_sample": None, "stop_sample": None, "evaluated_samples": int(mask.sum())})
    return rows, controls, result.filtered
