"""Feature/annotation alignment, provenance, caches and public output schema."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import dataset_builder as builder
from src.data_split import patient_id_for_record
from src.feature_extraction import FEATURE_COLUMNS, extract_heartbeat_features
from src.segmentation import segment_heartbeats


def fixture_features(peaks=(500, 1000, 1500, 2000, 2700)):
    ecg = np.sin(np.arange(3000) / 5)
    segments = segment_heartbeats(ecg, peaks, 360)
    return extract_heartbeat_features(ecg, 360, peaks, segments, "100", signal_channel="MLII", amplitude_unit="mV")


def fixture_annotation():
    return SimpleNamespace(sample=np.array([1, 500, 1005, 1500, 2000, 2400, 2600]),
                           symbol=["+", "N", "V", "/", "Q", "N", "~"])


def test_feature_annotation_alignment_and_coverage():
    peaks = [500, 1000, 1500, 2000, 2700]
    features = fixture_features(peaks)
    labeled, audit = builder.label_feature_rows(features, peaks, fixture_annotation(), 360, "100")
    assert list(labeled.columns) == list(builder.DATASET_COLUMNS)
    np.testing.assert_array_equal(labeled.rpeak_sample, [500, 1000])
    np.testing.assert_array_equal(labeled.annotation_index, [1, 2])
    np.testing.assert_array_equal(labeled.annotation_sample, [500, 1005])
    np.testing.assert_array_equal(labeled.class_label, [0, 1])
    assert labeled.iloc[1].matching_error_ms == pytest.approx(-5 / 360 * 1000)
    assert audit["unmatched_detections"] == audit["unmatched_expert_beats"] == 1
    assert audit["matched_excluded_beats"] == 2
    assert audit["retained_supervised_rows"] == 2
    assert audit["detection_metrics_all_beats"]["true_positives"] == 4
    assert labeled.patient_id.eq(patient_id_for_record("100")).all()
    assert np.isnan(labeled.iloc[0].previous_rr_ms)
    np.testing.assert_allclose(labeled[list(FEATURE_COLUMNS)],features.iloc[:2][list(FEATURE_COLUMNS)],equal_nan=True)
    assert set(FEATURE_COLUMNS).isdisjoint(builder.DATASET_METADATA_COLUMNS)
    assert "class_label" not in FEATURE_COLUMNS and len(FEATURE_COLUMNS) == 21
    builder.validate_dataset(labeled)


def test_excluded_beats_compete_before_label_exclusion():
    peaks = [505]
    features = fixture_features(peaks)
    # This detection belongs first to an excluded paced beat, not the nearby N.
    annotation = SimpleNamespace(sample=np.array([500, 540]), symbol=["/", "N"])
    labeled, audit = builder.label_feature_rows(features, peaks, annotation, 360, "100")
    assert labeled.empty
    assert audit["matched_excluded_beats"] == 1 and audit["unmatched_expert_beats"] == 1


def test_one_detection_per_annotation_and_incomplete_window_reporting():
    peaks = [500, 520]
    features = fixture_features(peaks)
    annotation = SimpleNamespace(sample=np.array([500]), symbol=["N"])
    labeled, audit = builder.label_feature_rows(features, peaks, annotation, 360, "100")
    assert len(labeled) == 1 and audit["unmatched_detections"] == 1
    dropped, dropped_audit = builder.label_feature_rows(features.iloc[1:], peaks, annotation, 360, "100")
    assert dropped.empty and dropped_audit["included_matches_without_complete_window"] == 1


def test_duplicate_features_annotations_and_unverified_records_fail():
    features = fixture_features()
    with pytest.raises(ValueError, match="Duplicate"):
        builder.label_feature_rows(pd.concat([features, features.iloc[:1]]), [500,1000,1500,2000,2700], fixture_annotation(), 360, "100")
    with pytest.raises(ValueError):
        builder.label_feature_rows(features, [500,1000,1500,2000,2700], SimpleNamespace(sample=np.array([500,500]),symbol=["N","V"]), 360, "100")
    with pytest.raises(ValueError):
        builder.label_feature_rows(features, [500,1000,1500,2000,2700], fixture_annotation(), 360, "118e24")


def test_schema_rejects_label_metadata_and_key_corruption():
    labeled, _ = builder.label_feature_rows(fixture_features(), [500,1000,1500,2000,2700], fixture_annotation(), 360, "100")
    for column, value in (("class_label",1), ("patient_id","wrong"), ("signal_channel","V1"), ("source_database","nstdb")):
        bad = labeled.copy()
        bad.loc[0,column] = value
        with pytest.raises(ValueError):
            builder.validate_dataset(bad)
    with pytest.raises(ValueError):
        builder.validate_dataset(labeled.assign(leaky_annotation_feature=1))
    with pytest.raises(ValueError):
        builder.validate_dataset(pd.concat([labeled,labeled.iloc[:1]],ignore_index=True))


def test_local_acquisition_reuses_files_and_refuses_nst(tmp_path, monkeypatch):
    directory = tmp_path / "mitdb" / "1.0.0"
    directory.mkdir(parents=True)
    for extension in ("hea","dat","atr"):
        (directory / f"118.{extension}").write_bytes(b"cached")
    monkeypatch.setattr(builder.wfdb,"dl_files",lambda *args,**kwargs: pytest.fail("Unexpected download"))
    assert builder.acquire_mitdb(tmp_path, ("118",), download=False) == directory
    with pytest.raises(FileNotFoundError):
        builder.acquire_mitdb(tmp_path, ("119",), download=False)
    with pytest.raises(ValueError):
        builder.acquire_mitdb(tmp_path, ("118e24",), download=False)


def test_required_lead_exclusion_and_channel_order(tmp_path, monkeypatch):
    path = tmp_path / "114.atr"
    path.write_bytes(b"annotation")
    header = SimpleNamespace(record_name="114",fs=360,sig_len=650000,sig_name=["V5","MLII"],units=["mV","mV"])
    monkeypatch.setattr(builder.wfdb,"rdheader",lambda path:header)
    selected=[]
    def read(path,physical,channels):
        selected.extend(channels)
        return SimpleNamespace(d_signal=np.zeros((650000,1),dtype=int),checksum=[0],init_value=[0],
                               dac=lambda inplace:np.zeros((650000,1)))
    monkeypatch.setattr(builder.wfdb,"rdrecord",read)
    monkeypatch.setattr(builder.wfdb,"rdann",lambda path,kind:SimpleNamespace(sample=np.array([100]),symbol=["N"],fs=360))
    values,ann,audit=builder.read_primary_record(tmp_path,"114")
    assert selected==[1] and audit["original_channel_index"]==1 and len(values)==650000
    header.sig_name=["V5","V1"]
    values,ann,audit=builder.read_primary_record(tmp_path,"114")
    assert values is None and ann is None and not audit["eligible"]


def test_intermediate_cache_schema_and_missing_values(tmp_path,monkeypatch):
    source=tmp_path/"source";source.mkdir()
    for ext in ("hea","dat","atr"):
        (source/f"100.{ext}").write_bytes(b"fixture")
    labeled,_=builder.label_feature_rows(fixture_features(),[500,1000,1500,2000,2700],fixture_annotation(),360,"100")
    calls=[]
    def build(*args,**kwargs):
        calls.append(1)
        return labeled,{"recording_id":"100","eligible":True}
    monkeypatch.setattr(builder,"build_record",build)
    first,a=builder.build_record_cached(source,"100",tmp_path/"derived")
    second,b=builder.build_record_cached(source,"100",tmp_path/"derived")
    assert len(calls)==1 and not a["cache_hit"] and b["cache_hit"]
    np.testing.assert_allclose(first[list(FEATURE_COLUMNS)],second[list(FEATURE_COLUMNS)],equal_nan=True)
    assert second.previous_rr_ms.isna().sum()==1


def test_frequency_and_error_metadata_cannot_silently_drift():
    features = fixture_features()
    with pytest.raises(ValueError, match="sampling frequency"):
        builder.label_feature_rows(features,[500,1000,1500,2000,2700],fixture_annotation(),250,"100")
    labeled,_=builder.label_feature_rows(features,[500,1000,1500,2000,2700],fixture_annotation(),360,"100")
    labeled.loc[0,"matching_error_ms"] = 100
    with pytest.raises(ValueError, match="errors disagree"):
        builder.validate_dataset(labeled)


def test_exported_dataset_schema_and_split_files(tmp_path,monkeypatch):
    import json
    import build_dataset as command
    records=("100","101","103","105")
    source=tmp_path/"source";source.mkdir()
    for record in records:
        for ext in ("hea","dat","atr"):
            (source/f"{record}.{ext}").write_bytes(b"fixture")
    monkeypatch.setattr(command,"acquire_mitdb",lambda *args,**kwargs:source)
    def generated(directory,record,*args,**kwargs):
        frame,audit=builder.label_feature_rows(fixture_features(),[500,1000,1500,2000,2700],fixture_annotation(),360,"100")
        frame["recording_id"]=record;frame["patient_id"]=patient_id_for_record(record)
        audit.update(recording_id=record,patient_id=patient_id_for_record(record),eligible=True,cache_hit=False)
        for row in audit["coverage_by_symbol"]:
            row["recording_id"]=record
        return frame,audit
    monkeypatch.setattr(command,"build_record_cached",generated)
    output=tmp_path/"output"
    summary=command.build_dataset(tmp_path,output,records=records,download=False)
    assert summary["heartbeat_count"]==8
    assert json.loads((output/"feature_columns.json").read_text())==list(FEATURE_COLUMNS)
    schema=json.loads((output/"dataset_schema.json").read_text())
    assert schema["target_column"]=="class_label" and len(schema["metadata_columns"])==16
    train=pd.read_csv(output/"train.csv",dtype={"recording_id":str})
    test=pd.read_csv(output/"test.csv",dtype={"recording_id":str})
    assert len(train)+len(test)==8
    assert set(train.patient_id).isdisjoint(test.patient_id)
    assert train.previous_rr_ms.isna().sum()+test.previous_rr_ms.isna().sum()==4
    assert list(train.columns)==list(test.columns)==list(builder.DATASET_COLUMNS)
