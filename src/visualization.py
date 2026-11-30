"""Save noninteractive ECG time-domain and Welch PSD comparison figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .preprocessing import positive_number, validate_signal


def save_comparison_plots(raw, filtered, engine, output_directory, *,
                          reference=None, display_seconds=10.0):
    """Save two PNGs and return their paths; close figures after writing."""
    raw = validate_signal(raw)
    filtered = validate_signal(filtered)
    if raw.shape != filtered.shape:
        raise ValueError("Raw and filtered recordings must have the same shape.")
    if reference is not None:
        reference = validate_signal(reference)
        if reference.shape != raw.shape:
            raise ValueError("Reference must match the recording shape.")
    duration = positive_number(display_seconds, "Display duration")
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    count = min(len(raw), max(2, int(duration * engine.sampling_frequency)))
    time = np.arange(count) / engine.sampling_frequency
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(time, raw[:count], linewidth=0.8, label="Raw")
    axes[1].plot(time, filtered[:count], linewidth=0.8, label="Filtered")
    if reference is not None:
        for axis in axes:
            axis.plot(time, reference[:count], alpha=0.65, linewidth=0.8, label="Clean reference")
    for axis in axes:
        axis.set_ylabel("Amplitude (input units)")
        axis.legend(loc="upper right")
        axis.grid(alpha=0.2)
    axes[1].set_xlabel("Time (s)")
    fig.suptitle("Offline ECG filtration — research prototype")
    fig.tight_layout()
    time_path = directory / "ecg_comparison.png"
    fig.savefig(time_path, dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 5))
    traces = [("Raw", raw), ("Filtered", filtered)]
    if reference is not None:
        traces.append(("Clean reference", reference))
    for label, values in traces:
        frequencies, density = engine.power_spectral_density(values)
        axis.semilogy(frequencies, np.maximum(density, np.finfo(float).tiny), label=label)
    axis.set(xlabel="Frequency (Hz)", ylabel="PSD (input units²/Hz)",
             title="Welch PSD — Hann window, DC detrended")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    frequency_path = directory / "psd_comparison.png"
    fig.savefig(frequency_path, dpi=150)
    plt.close(fig)
    return time_path, frequency_path
