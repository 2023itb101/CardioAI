"""Small, version-checked WFDB cache for the paired MIT-BIH/NST benchmark."""

from contextlib import redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
import wfdb

from .preprocessing import validate_signal

VERSION = "1.0.0"
REFERENCE_RECORDS = ("118", "119")
SNR_LEVELS = (-6, 0, 6, 12, 18, 24)


def noisy_record_name(reference, snr):
    """Map a nominal SNR to the published record name (negative six is e_6)."""
    if reference not in REFERENCE_RECORDS or snr not in SNR_LEVELS:
        raise ValueError("Use reference 118/119 and SNR -6, 0, 6, 12, 18 or 24.")
    return f"{reference}e{'_6' if snr == -6 else f'{snr:02d}'}"


def cache_datasets(cache_directory="data", download=True):
    """Download only missing waveform/header/annotation sets using WFDB.

    Fully cached runs make no network requests. WFDB validates downloads;
    read_cached_record additionally verifies decoded signal checksums. Current
    WFDB resolves the latest version, so reject a version other than 1.0.0.
    """
    root = Path(cache_directory)
    groups = {"mitdb": list(REFERENCE_RECORDS),
              "nstdb": [noisy_record_name(ref, snr) for ref in REFERENCE_RECORDS for snr in SNR_LEVELS]}
    for database, records in groups.items():
        directory = root / database / VERSION
        files = [f"{name}.{ext}" for name in records for ext in ("hea", "dat", "atr")]
        missing = [name for name in files if not (directory / name).is_file()
                   or (directory / name).stat().st_size == 0]
        if not missing:
            continue
        if not download:
            raise FileNotFoundError(f"Missing {len(missing)} cached files in {directory}. Run benchmark_filters.py --download-only.")
        directory.mkdir(parents=True, exist_ok=True)
        try:
            if wfdb.io.download.get_version(database) != VERSION:
                raise RuntimeError(f"{database} latest version changed; this benchmark requires {VERSION}.")
            with redirect_stdout(StringIO()):
                wfdb.dl_files(database, str(directory), files=files, overwrite=False)
        except Exception as error:
            raise RuntimeError(
                f"WFDB download failed for {database}: {type(error).__name__}: {error}. "
                "Retry locally: .\\.venv\\Scripts\\python.exe benchmark_filters.py --download-only"
            ) from error
    return root


def read_cached_record(cache_directory, database, name):
    """Read physical mV samples after checking headers and digital checksums."""
    if database not in ("mitdb", "nstdb"):
        raise ValueError("Unsupported database.")
    allowed = REFERENCE_RECORDS if database == "mitdb" else tuple(
        noisy_record_name(ref, snr) for ref in REFERENCE_RECORDS for snr in SNR_LEVELS)
    if name not in allowed:
        raise ValueError("Unsupported record.")
    path = Path(cache_directory) / database / VERSION / name
    record = wfdb.rdrecord(str(path), physical=False)
    if record.fs != 360 or record.sig_len != 650000:
        raise ValueError(f"Unexpected sampling frequency or length: {name}.")
    if record.sig_name != ["MLII", "V1"] or record.units != ["mV", "mV"]:
        raise ValueError(f"Unexpected leads or units: {name}.")
    if record.d_signal.shape != (record.sig_len, 2):
        raise ValueError("Decoded recording dimensions disagree with the header.")
    for channel in range(2):
        # WFDB headers in the wild use signed or unsigned representations of
        # the same 16-bit checksum. Compare their bit patterns, not their signs.
        checksum = int(np.sum(record.d_signal[:, channel], dtype=np.int64)) % 65536
        if checksum != record.checksum[channel] % 65536 or record.d_signal[0, channel] != record.init_value[channel]:
            raise ValueError(f"Digital checksum/initial sample mismatch: {name}, channel {channel}.")
    physical = record.dac(inplace=False)
    for channel in range(2):
        validate_signal(physical[:, channel])
    record.p_signal = physical
    record.d_signal = None
    return record


@dataclass
class AlignedPair:
    """One verified channel pair; observed has only the initial offset removed."""

    reference: np.ndarray
    observed: np.ndarray
    sampling_frequency: float
    metadata: dict


def align_pair(reference, observed, channel="MLII"):
    """Verify metadata and waveform alignment without shifting or resampling.

    NST headers yield a fixed initial offset relative to MITDB. Estimate this
    from the documented first five noise-free minutes and remove it once from
    the whole observed recording. Preserve subsequent protocol offset changes.
    """
    if reference.fs != observed.fs or reference.sig_len != observed.sig_len:
        raise ValueError("Reference and observed sampling rates/lengths differ.")
    if reference.fs != 360 or reference.sig_len != 650000:
        raise ValueError("Expected full 650000-sample, 360 Hz NST pair.")
    if channel not in reference.sig_name or channel not in observed.sig_name:
        raise ValueError(f"Channel {channel} is absent from a paired record.")
    ri, oi = reference.sig_name.index(channel), observed.sig_name.index(channel)
    if reference.units[ri] != "mV" or observed.units[oi] != "mV":
        raise ValueError("Both selected channels must use mV.")
    clean = validate_signal(reference.p_signal[:, ri])
    noisy = validate_signal(observed.p_signal[:, oi])
    if len(clean) != reference.sig_len or clean.shape != noisy.shape:
        raise ValueError("Actual arrays do not match declared lengths.")
    learning_samples = int(300 * reference.fs)
    residual = noisy[:learning_samples] - clean[:learning_samples]
    offset = float(np.median(residual))
    tolerance = max(1 / reference.adc_gain[ri], 1 / observed.adc_gain[oi]) * 1.01
    max_error = float(np.max(np.abs(residual - offset)))
    if max_error > tolerance:
        raise ValueError("Initial noise-free waveforms do not align within one ADC step.")
    noisy -= offset
    # Later 'noise-free' intervals may retain a constant offset from nst.
    # Verify their shape too, rejecting channel/lag mismatches without fitting a lag.
    quiet_errors = []
    for start in range(420, int(len(clean) / reference.fs), 240):
        stop = min(start + 120, len(clean) / reference.fs)
        section = noisy[int(start * reference.fs):int(stop * reference.fs)] - clean[int(start * reference.fs):int(stop * reference.fs)]
        error = float(np.max(np.abs(section - np.median(section))))
        quiet_errors.append(error)
        if error > tolerance:
            raise ValueError("A later noise-free interval fails sample alignment verification.")
    return AlignedPair(clean, noisy, float(reference.fs), {
        "reference_record": reference.record_name, "observed_record": observed.record_name,
        "channel": channel, "reference_channel_index": ri, "observed_channel_index": oi,
        "units": "mV", "sampling_frequency": float(reference.fs), "sample_count": len(clean),
        "initial_offset_removed_mv": offset, "learning_alignment_max_error_mv": max_error,
        "quiet_alignment_max_error_mv": max(quiet_errors, default=0),
        "alignment_tolerance_mv": tolerance,
    })


def load_pair(cache_directory, reference_name, snr, channel="MLII"):
    """Audit annotations and verify waveform alignment independently.

    Current 119 reference annotations have revised positions compared with NST.
    Equal annotation times are useful evidence, but not required when waveform
    checks establish sample alignment. Never shift ECGs to fit annotation edits.
    """
    observed_name = noisy_record_name(reference_name, snr)
    reference = read_cached_record(cache_directory, "mitdb", reference_name)
    observed = read_cached_record(cache_directory, "nstdb", observed_name)
    root = Path(cache_directory)
    first = wfdb.rdann(str(root / "mitdb" / VERSION / reference_name), "atr")
    second = wfdb.rdann(str(root / "nstdb" / VERSION / observed_name), "atr")
    if first.sample.shape != second.sample.shape or first.symbol != second.symbol:
        raise ValueError("Paired annotation counts/symbols differ; inspect the dataset versions.")
    pair = align_pair(reference, observed, channel)
    differences = second.sample - first.sample
    pair.metadata["annotation_samples_identical"] = bool(np.array_equal(first.sample, second.sample))
    pair.metadata["annotation_position_difference_count"] = int(np.count_nonzero(differences))
    pair.metadata["annotation_max_position_difference_samples"] = int(np.max(np.abs(differences), initial=0))
    pair.metadata["waveform_alignment_verified"] = True
    pair.metadata["nominal_snr_db"] = snr
    return pair


def cache_manifest(cache_directory):
    """Small file provenance manifest; never serialize raw ECG arrays."""
    root = Path(cache_directory)
    manifest = []
    for database in ("mitdb", "nstdb"):
        for path in sorted((root / database / VERSION).glob("*")):
            if path.suffix in (".dat", ".hea", ".atr"):
                digest = sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                manifest.append({"file": path.relative_to(root).as_posix(),
                                 "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    return manifest
