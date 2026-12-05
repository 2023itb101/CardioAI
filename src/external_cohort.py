"""Local WFDB adapter for a prospectively reviewed external release."""

import json
from pathlib import Path
import re

import numpy as np
import wfdb

from .dataset_builder import file_hash
from .external_validation import FS, annotation_events, beat_mapping
from .inference import ECGInput
from .preprocessing import ECGFilterEngine, validate_signal

TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z", re.ASCII)
REQUIRED_EVIDENCE = ("source_url", "access_terms", "acquisition_source", "independence_evidence",
                     "patient_id_source", "acquisition_evidence", "annotation_evidence", "record_selection",
                     "development_exposure", "protocol_deviations")


def required_text(obj, key):
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError(f"Supply a nonempty, trimmed {key}.")
    return value


def token(obj, key):
    value = required_text(obj, key)
    if not TOKEN.fullmatch(value):
        raise ValueError(f"Invalid {key}; use a plain identifier without any path.")
    return value


def review_manifest(manifest, protocol_id):
    """Check a pre-scoring declaration. Source evidence requires human review."""
    if not isinstance(manifest, dict) or manifest.get("protocol_id") != protocol_id:
        raise ValueError(f"Cohort manifest must name frozen protocol {protocol_id}.")
    if manifest.get("eligibility") != "reviewed_eligible":
        raise ValueError("A source-reviewed compatible independent cohort has not been declared.")
    cohort_id = token(manifest, "cohort_id")
    if cohort_id.lower() in {"mitdb", "nstdb", "mitdb_pwave", "mitdb-pwave", "fixture"}:
        raise ValueError("The benchmark, its derived cohorts and fixtures are ineligible.")
    token(manifest, "release")
    for field in REQUIRED_EVIDENCE:
        required_text(manifest, field)
    if (manifest.get("verified_independent") is not True or manifest.get("verified_patient_grouping") is not True
            or manifest.get("verified_expert_beat_annotations") is not True):
        raise ValueError("Document verified independence, patient grouping and expert beat annotations.")
    acquisition = manifest.get("acquisition")
    if (acquisition != {"lead": "MLII", "sampling_frequency_hz": FS, "amplitude_unit": "mV",
                        "raw_unfiltered": True, "decoding": "wfdb_adc_to_physical"}
            or acquisition["raw_unfiltered"] is not True):
        raise ValueError("Primary eligibility requires documented raw MLII at 360 Hz in calibrated mV.")
    if token(manifest, "annotation_extension").lower() in {"hea", "dat"}:
        raise ValueError("Declare a dedicated expert annotation extension.")
    beat_mapping(manifest.get("annotation_mapping"))
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("List the complete predeclared record selection, including known exclusions.")
    seen = set()
    exposed_patients = set()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Every record must declare its ID and patient disposition.")
        record_id = token(row, "recording_id")
        if record_id in seen:
            raise ValueError(f"Duplicate record {record_id} in cohort manifest.")
        seen.add(record_id)
        if row.get("exclusion_reason") is not None:
            required_text(row, "exclusion_reason")
        else:
            token(row, "patient_id")
        if row.get("loader_development_exposure") is True:
            exposed_patients.add(token(row, "patient_id"))
        if type(row.get("loader_development_exposure")) is not bool:
            raise ValueError(f"Declare loader development exposure explicitly for {record_id}.")
    for row in records:
        if row.get("patient_id") in exposed_patients and row.get("exclusion_reason") is None:
            raise ValueError("Prespecify exclusions for all records of patients exposed during loader development.")
    return manifest


def original_input_hashes():
    manifest = json.loads(Path("results/dataset/source_manifest.json").read_text(encoding="utf-8"))
    roots = (Path("results/benchmark/metadata.json"), Path("results/rpeaks/metadata.json"))
    hashes = {row["sha256"] for row in manifest if row["file"].endswith(".dat")}
    for path in roots:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        hashes.update(re.findall(r'"([a-f0-9]{64})"', json.dumps(metadata)))
    return hashes


def local_file(root, name):
    """Constrain the adapter to flat cached files and prevent path escapes."""
    if not TOKEN.fullmatch(name) or (root / name).resolve().parent != root.resolve():
        raise ValueError(f"Unsupported or nonlocal WFDB file: {name!r}.")
    path = root / name
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Cache file missing or empty: {name}.")
    return path


def read_external_record(root, row, manifest, hashes, original_hashes=frozenset()):
    """Verify one cached single-segment recording and decode ADC values to mV."""
    record_id = token(row, "recording_id")
    token(row, "patient_id")
    extension = token(manifest, "annotation_extension")
    root = Path(root)
    header_path = local_file(root, f"{record_id}.hea")
    hashes[header_path.name] = file_hash(header_path)
    record_path = str(root / record_id)
    header = wfdb.rdheader(record_path)
    if header.record_name != record_id:
        raise ValueError("WFDB header recording ID differs from the declared record ID.")
    if not isinstance(header, wfdb.Record) or not header.sig_name:
        raise ValueError("Supply an unmodified single-segment WFDB record.")
    if header.fs != FS or header.sig_name.count("MLII") != 1:
        raise ValueError("WFDB header must show 360 Hz and exactly one explicitly named MLII channel.")
    index = header.sig_name.index("MLII")
    if header.units[index] != "mV" or not np.isfinite(header.adc_gain[index]) or header.adc_gain[index] <= 0:
        raise ValueError("MLII must have a positive ADC gain and calibrated mV units.")
    # WFDB supplies defaults if these fields are omitted. Require actual calibration metadata.
    signal_lines = [line.split() for line in header_path.read_text(encoding="ascii").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")][1:]
    calibration = signal_lines[index][2] if len(signal_lines[index]) > 2 else ""
    if not calibration.endswith("/mV"):
        required_text(manifest, "wfdb_default_mV_evidence")
    if not re.match(r"^[0-9]+(?:\.[0-9]+)?", calibration):
        raise ValueError("The original MLII header must explicitly record ADC gain.")
    if (header.samps_per_frame[index] not in (None, 1) or header.skew[index] not in (None, 0)
            or not isinstance(header.sig_len, int) or header.sig_len < ECGFilterEngine(FS).minimum_samples):
        raise ValueError("Use a valid-length original uniform sample grid without intersample skew or averaging.")
    # Hash every declared payload even though only the named MLII channel is decoded.
    for name in sorted(set(header.file_name) | {f"{record_id}.{extension}"}):
        hashes[name] = file_hash(local_file(root, name))
        if hashes[name] in original_hashes:
            raise ValueError(f"{name} matches a frozen benchmark input hash.")
    record = wfdb.rdrecord(record_path, physical=False, channels=[index])
    digital = record.d_signal[:, 0]
    if len(digital) != header.sig_len:
        raise ValueError("Decoded sample count disagrees with the WFDB header.")
    if header.checksum[index] is not None and int(digital.sum(dtype=np.int64)) % 65536 != header.checksum[index] % 65536:
        raise ValueError("Digital waveform checksum disagrees with the WFDB header.")
    if header.init_value[index] is not None and digital[0] != header.init_value[index]:
        raise ValueError("First digital sample disagrees with the WFDB header.")
    samples = validate_signal(record.dac(inplace=False)[:, 0])
    annotation = wfdb.rdann(record_path, extension)
    if annotation.record_name != record_id or annotation.fs not in (None, FS):
        raise ValueError("Annotation identity or sampling frequency disagrees with the waveform.")
    events = annotation_events(annotation.sample, annotation.symbol, len(samples), manifest["annotation_mapping"])
    return ECGInput(samples, FS, record_id, "MLII", "mV", True, manifest["cohort_id"]), events
