"""Cache/alignment tests use generated data and mocks; network is never required."""

from copy import copy
from types import SimpleNamespace

import numpy as np
import pytest
import wfdb

from src import dataset_loader as loader


@pytest.fixture
def records():
    n, fs = 650000, 360
    time = np.arange(n) / fs
    physical = np.column_stack([np.sin(2 * np.pi * 7 * time), 0.5 * np.sin(2 * np.pi * 11 * time)])
    common = dict(fs=fs, sig_len=n, sig_name=["MLII", "V1"], units=["mV", "mV"], adc_gain=[200, 200])
    reference = SimpleNamespace(record_name="118", p_signal=physical, **common)
    observed = SimpleNamespace(record_name="118e24", p_signal=physical - 5.12, **common)
    return reference, observed


def test_record_names():
    assert [loader.noisy_record_name("118", snr) for snr in loader.SNR_LEVELS] == [
        "118e_6", "118e00", "118e06", "118e12", "118e18", "118e24"]
    with pytest.raises(ValueError):
        loader.noisy_record_name("100", 6)
    with pytest.raises(ValueError):
        loader.noisy_record_name("118", 7)


def test_cache_is_reused_without_network(tmp_path, monkeypatch):
    calls = []

    def download(database, directory, files, overwrite):
        calls.append(database)
        for name in files:
            (loader.Path(directory) / name).write_bytes(b"fixture")

    monkeypatch.setattr(loader.wfdb.io.download, "get_version", lambda database: "1.0.0")
    monkeypatch.setattr(loader.wfdb, "dl_files", download)
    loader.cache_datasets(tmp_path)
    assert calls == ["mitdb", "nstdb"]
    monkeypatch.setattr(loader.wfdb.io.download, "get_version", lambda database: pytest.fail("Network on cache hit"))
    loader.cache_datasets(tmp_path, download=False)
    loader.cache_datasets(tmp_path)
    assert len(loader.cache_manifest(tmp_path)) == 42
    assert all(len(item["sha256"]) == 64 for item in loader.cache_manifest(tmp_path))


def test_missing_cache_and_download_failure(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        loader.cache_datasets(tmp_path, download=False)
    monkeypatch.setattr(loader.wfdb.io.download, "get_version", lambda database: "2.0.0")
    with pytest.raises(RuntimeError, match="requires 1.0.0"):
        loader.cache_datasets(tmp_path)
    monkeypatch.setattr(loader.wfdb.io.download, "get_version", lambda database: "1.0.0")

    def fail(*args, **kwargs):
        raise ConnectionError("offline fixture")

    monkeypatch.setattr(loader.wfdb, "dl_files", fail)
    with pytest.raises(RuntimeError, match="--download-only"):
        loader.cache_datasets(tmp_path)


def test_offset_correction_and_named_channel_selection(records):
    reference, observed = records
    original = observed.p_signal.copy()
    pair = loader.align_pair(reference, observed, "V1")
    np.testing.assert_allclose(pair.reference, pair.observed, atol=1e-14)
    np.testing.assert_array_equal(observed.p_signal, original)
    assert pair.metadata["initial_offset_removed_mv"] == pytest.approx(-5.12)
    swapped = copy(observed)
    swapped.sig_name = ["V1", "MLII"]
    swapped.p_signal = observed.p_signal[:, ::-1]
    np.testing.assert_allclose(loader.align_pair(reference, swapped, "MLII").observed,
                               reference.p_signal[:, 0], atol=1e-14)


@pytest.mark.parametrize("fault", ["fs", "length", "units", "missing_channel", "shift", "quiet_mismatch", "nan"])
def test_pair_validation(records, fault):
    reference, observed = records
    if fault == "fs":
        observed.fs = 250
    elif fault == "length":
        observed.sig_len -= 1
    elif fault == "units":
        observed.units = ["V", "mV"]
    elif fault == "missing_channel":
        observed.sig_name = ["ECG", "V1"]
    elif fault == "shift":
        observed.p_signal = np.roll(observed.p_signal, 1, axis=0)
    elif fault == "quiet_mismatch":
        observed.p_signal[430 * 360, 0] += 1
    else:
        observed.p_signal[0, 0] = np.nan
    with pytest.raises(ValueError):
        loader.align_pair(reference, observed)


def test_copied_annotations_are_checked(records, monkeypatch):
    reference, observed = records
    monkeypatch.setattr(loader, "read_cached_record", lambda root, db, name: reference if db == "mitdb" else observed)
    monkeypatch.setattr(loader.wfdb, "rdann", lambda path, ext: SimpleNamespace(sample=np.array([1, 10]), symbol=["N", "N"]))
    assert loader.load_pair("unused", "118", 24).metadata["annotation_samples_identical"]
    monkeypatch.setattr(loader.wfdb, "rdann", lambda path, ext: SimpleNamespace(
        sample=np.array([1, 10 if "mitdb" in path else 11]), symbol=["N", "N"]))
    changed = loader.load_pair("unused", "118", 24)
    assert not changed.metadata["annotation_samples_identical"]
    assert changed.metadata["annotation_position_difference_count"] == 1
    assert changed.metadata["waveform_alignment_verified"]
    monkeypatch.setattr(loader.wfdb, "rdann", lambda path, ext: SimpleNamespace(
        sample=np.array([1, 10]), symbol=["N", "N" if "mitdb" in path else "V"]))
    with pytest.raises(ValueError, match="counts/symbols differ"):
        loader.load_pair("unused", "118", 24)


def test_wfdb_decode_and_checksum_validation(tmp_path):
    directory = tmp_path / "mitdb" / loader.VERSION
    directory.mkdir(parents=True)
    values = np.zeros((650000, 2), dtype=np.int16)
    values[10, :] = [123, -321]
    wfdb.wrsamp("118", fs=360, units=["mV", "mV"], sig_name=["MLII", "V1"],
                d_signal=values, fmt=["16", "16"], adc_gain=[200, 200], baseline=[0, 0],
                write_dir=str(directory))
    record = loader.read_cached_record(tmp_path, "mitdb", "118")
    assert record.p_signal[10, 0] == pytest.approx(123 / 200)
    with (directory / "118.dat").open("r+b") as stream:
        stream.seek(100)
        stream.write(b"\x01")
    with pytest.raises(ValueError, match="checksum"):
        loader.read_cached_record(tmp_path, "mitdb", "118")


def test_real_cache_when_available():
    root = loader.Path(__file__).resolve().parents[1] / "data"
    if not (root / "nstdb" / loader.VERSION / "119e24.dat").exists():
        pytest.skip("Optional real-data cache not present; unit tests remain offline.")
    for reference in loader.REFERENCE_RECORDS:
        for snr in loader.SNR_LEVELS:
            for channel in ("MLII", "V1"):
                pair = loader.load_pair(root, reference, snr, channel)
                assert len(pair.reference) == len(pair.observed) == 650000
                assert pair.metadata["waveform_alignment_verified"]
