"""Audit public MIMIC demo linkage without constructing clinical endpoints."""

import csv
from datetime import datetime, timezone
import gzip
import io
import json
from pathlib import Path
import re
from urllib.request import urlopen

from src.longitudinal_cohort import sha256

ROOT = Path(__file__).resolve().parent
CLINICAL = "https://physionet.org/files/mimic-iv-demo/2.2/hosp/"
ECG = "https://physionet.org/files/mimic-iv-ecg-demo/0.1/"
SOURCES = {"patients.csv.gz": CLINICAL + "patients.csv.gz",
           "admissions.csv.gz": CLINICAL + "admissions.csv.gz",
           "record_list.csv": ECG + "record_list.csv"}
MAX_BYTES = 2_000_000


def cache_metadata(directory, name, url):
    path = directory / name
    if not path.is_file():
        with urlopen(url, timeout=20) as response:
            data = response.read(MAX_BYTES + 1)
        if not data or len(data) > MAX_BYTES:
            raise ValueError("Public demo metadata download is empty or exceeds the size limit")
        temp = path.with_suffix(path.suffix + ".download")
        temp.write_bytes(data)
        temp.replace(path)
    return path


def read_metadata(path):
    data = path.read_bytes()
    if path.suffix == ".gz":
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Public demo metadata exceeds the parse limit")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def summarize(patients, admissions, ecgs):
    subject_ids = {row["subject_id"] for row in patients}
    admission_ids = {row["subject_id"] for row in admissions}
    ecg_ids = {row["subject_id"] for row in ecgs}
    if (not subject_ids or "" in subject_ids | admission_ids | ecg_ids
            or len(subject_ids) != len(patients)):
        raise ValueError("Invalid public demo subject manifest")
    if len({row["hadm_id"] for row in admissions}) != len(admissions):
        raise ValueError("Duplicate admissions in public demo")
    for row in ecgs:
        if not re.fullmatch(r"[0-9]+", row["subject_id"]):
            raise ValueError("Invalid ECG demo linkage key")
    return {"clinical_demo_subjects": len(subject_ids), "admission_rows": len(admissions),
            "admission_subjects": len(admission_ids), "admission_subjects_outside_clinical_demo": len(admission_ids - subject_ids),
            "ecg_inventory_rows": len(ecgs), "ecg_inventory_subjects": len(ecg_ids),
            "ecg_subjects_also_in_clinical_demo": len(subject_ids & ecg_ids),
            "ecg_subjects_also_with_an_admission": len(subject_ids & ecg_ids & admission_ids),
            "ecg_subjects_outside_clinical_demo": len(ecg_ids - subject_ids)}


def main():
    cache = ROOT / "data/longitudinal/public_mimic_demo"
    cache.mkdir(parents=True, exist_ok=True)
    paths = {name: cache_metadata(cache, name, url) for name, url in SOURCES.items()}
    summary = summarize(*(read_metadata(path) for path in paths.values()))
    output = {"status": "public_metadata_linkage_only", **summary,
              "primary_endpoint_eligible": False,
              "limitation": "Hospital and ECG metadata do not establish the ARIC Visit 5 ADHF endpoint or its surveillance.",
              "waveforms_downloaded": False, "endpoint_labels_created": False,
              "checked_utc": datetime.now(timezone.utc).isoformat(),
              "sources": {name: {"url": url, "sha256": sha256(paths[name])} for name, url in SOURCES.items()}}
    target = ROOT / "results/longitudinal/public_demo_linkage.json"
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
