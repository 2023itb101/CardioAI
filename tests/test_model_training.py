"""Pipeline isolation, exact input schema, grouped CV and persistence."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.data_split import patient_id_for_record, split_patientwise
from src.dataset_builder import file_hash, label_feature_rows
from src.feature_extraction import FEATURE_COLUMNS, extract_heartbeat_features
from src.model_training import (FeatureSchema, cross_validate_models, grouped_folds, load_verified_splits,
                                make_models, save_and_verify, select_features, smoke_sample)
from src.segmentation import segment_heartbeats
from types import SimpleNamespace


def training_frame():
    generator = np.random.default_rng(18)
    frame = pd.DataFrame(generator.normal(size=(100, 21)), columns=FEATURE_COLUMNS)
    frame["class_label"] = np.tile([0, 1], 50)
    frame["patient_id"] = np.repeat([patient_id_for_record(r) for r in
                                    ("100", "101", "103", "105", "106", "108", "109", "111", "112", "113")], 10)
    frame.loc[0, FEATURE_COLUMNS[0]] = np.nan
    return frame


def test_allowlist_excludes_metadata_and_preserves_missing():
    frame = training_frame()
    frame["annotation_symbol"] = "V"
    frame["rpeak_sample"] = 123
    features = select_features(frame)
    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert features.shape == (100, 21)
    assert np.isnan(features.iloc[0, 0])
    features.iloc[1, 0] = 999
    assert frame.iloc[1, 0] != 999


def test_smoke_keeps_small_patients_without_oversampling():
    frame = training_frame().iloc[:23]
    sample = smoke_sample(frame, per_patient=8)
    assert sorted(sample.groupby("patient_id").size()) == [3, 8, 8]
    assert not sample.duplicated().any()
    pd.testing.assert_frame_equal(sample, smoke_sample(frame, per_patient=8))


@pytest.mark.parametrize("mutation", ["metadata", "order", "missing", "duplicate", "string", "inf", "array", "empty"])
def test_pipeline_schema_rejection(mutation):
    X = select_features(training_frame())
    if mutation == "metadata": X["class_label"] = 1
    if mutation == "order": X = X[X.columns[::-1]]
    if mutation == "missing": X = X.iloc[:, :-1]
    if mutation == "duplicate": X.columns = [*X.columns[:-1], X.columns[0]]
    if mutation == "string": X[X.columns[0]] = "invalid"
    if mutation == "inf": X.iloc[0, 0] = np.inf
    if mutation == "array": X = X.to_numpy()
    if mutation == "empty": X = X.iloc[:0]
    with pytest.raises(ValueError):
        FeatureSchema().fit(X)


def test_fold_fitted_medians_scaler_and_empty_columns():
    X = select_features(training_frame())
    X.iloc[:, 1] = np.nan
    y = training_frame().class_label
    model = make_models(trees=3)["logistic_unweighted"]
    model.fit(X.iloc[:60], y.iloc[:60])
    imputer = model.named_steps["imputer"]
    assert imputer.statistics_[0] == pytest.approx(X.iloc[:60, 0].median())
    assert imputer.statistics_[1] == 0
    assert imputer.transform(X.iloc[60:]).shape == (40, 21)
    np.testing.assert_allclose(model.named_steps["scaler"].mean_, imputer.transform(X.iloc[:60]).mean(axis=0))
    original = imputer.statistics_.copy()
    extreme = X.iloc[60:].copy()
    extreme.iloc[:, 0] = 1e8
    model.predict(extreme)
    np.testing.assert_array_equal(original, imputer.statistics_)
    assert "scaler" not in make_models(trees=3)["forest_unweighted"].named_steps


def test_fixed_configurations_and_clone_isolation():
    models = make_models(trees=3)
    assert len(models) == 5
    for name, model in models.items():
        assert model.named_steps["imputer"].keep_empty_features
        assert model.named_steps["imputer"].strategy == "median"
        if "balanced" in name and "unweighted" not in name:
            assert model.named_steps["classifier"].class_weight == "balanced"
        assert not hasattr(clone(model).named_steps["imputer"], "statistics_")


def test_grouped_folds_reproducible_and_no_leakage():
    frame = training_frame()
    folds = grouped_folds(frame)
    assert len(folds) == 5
    seen = []
    for (a, b), (c, d) in zip(folds, grouped_folds(frame)):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        assert set(frame.iloc[a].patient_id).isdisjoint(frame.iloc[b].patient_id)
        assert set(frame.iloc[a].class_label) == set(frame.iloc[b].class_label) == {0, 1}
        seen.extend(b)
    assert sorted(seen) == list(range(len(frame)))


def test_infeasible_groups_never_fall_back_to_beatwise():
    frame = training_frame()
    frame["patient_id"] = np.where(frame.class_label == 0, "only_normal", "only_abnormal")
    with pytest.raises(ValueError, match="No feasible"):
        grouped_folds(frame)


def test_cv_entire_pipelines_are_cloned_and_selection_is_training_only():
    frame = training_frame()
    models = make_models(trees=3, jobs=1)
    result, summary, selected, audit = cross_validate_models(frame, models, max_folds=2)
    assert len(result) == 10 and len(summary) == 5
    assert selected != "dummy_majority"
    expected = summary.loc[summary.model != "dummy_majority"].sort_values(
        ["cv_f1_mean", "cv_balanced_accuracy_mean", "cv_average_precision_mean", "model"], ascending=[False, False, False, True])
    assert selected == expected.iloc[0].model
    assert all(row["patient_overlap"] == 0 for row in audit)
    assert all(not hasattr(model.named_steps["imputer"], "statistics_") for model in models.values())


@pytest.mark.parametrize("name", list(make_models(trees=3)))
def test_reproducibility_and_persistence(name, tmp_path):
    frame = training_frame()
    X = select_features(frame)
    prototype = make_models(trees=3, jobs=1)[name]
    a, b = clone(prototype).fit(X, frame.class_label), clone(prototype).fit(X, frame.class_label)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    digest = save_and_verify(a, tmp_path / "pipeline.joblib", X)
    assert len(digest) == 64


def export_fixture(root):
    tables = []
    for record in ("100", "101", "103", "105", "106", "108", "109", "111", "112", "113"):
        peaks = np.array([200, 500, 800, 1100])
        signal = np.sin(np.arange(1500) / 15)
        segments = segment_heartbeats(signal, peaks, 360)
        features = extract_heartbeat_features(signal, 360, peaks, segments, record, signal_channel="MLII", amplitude_unit="mV")
        labeled, _ = label_feature_rows(features, peaks, SimpleNamespace(sample=peaks, symbol=["N", "V", "N", "V"]), 360, record)
        tables.append(labeled)
    train, test, manifest = split_patientwise(pd.concat(tables, ignore_index=True))
    for name, table in (("train", train), ("test", test)):
        table.to_csv(root / f"{name}.csv", index=False)
        manifest[f"{name}_sha256"] = file_hash(root / f"{name}.csv")
    manifest.update(mode="patient_holdout", split_performed=True)
    (root / "split_manifest.json").write_text(json.dumps(manifest))
    (root / "feature_columns.json").write_text(json.dumps(list(FEATURE_COLUMNS)))
    return train, test, manifest


def test_load_exported_split_and_preserve_nan(tmp_path):
    original_train, original_test, _ = export_fixture(tmp_path)
    train, test, _ = load_verified_splits(tmp_path)
    assert train.shape == original_train.shape and test.shape == original_test.shape
    assert select_features(train).isna().sum().sum() == select_features(original_train).isna().sum().sum()


@pytest.mark.parametrize("corruption", ["hash", "feature_order", "duplicate", "membership", "overlap", "label"])
def test_export_corruption_rejected(tmp_path, corruption):
    train, test, manifest = export_fixture(tmp_path)
    if corruption == "hash":
        with (tmp_path / "train.csv").open("a") as stream: stream.write("\n")
    if corruption == "feature_order":
        (tmp_path / "feature_columns.json").write_text(json.dumps(list(FEATURE_COLUMNS)[::-1]))
    if corruption == "duplicate":
        train = pd.concat([train, train.iloc[:1]], ignore_index=True)
    if corruption == "membership": manifest["train_rows"] += 1
    if corruption == "overlap":
        test = train.copy()
        for field in ("patients", "records", "rows", "class_counts"):
            manifest[f"test_{field}"] = manifest[f"train_{field}"]
    if corruption == "label": train.loc[0, "class_label"] = 1 - train.loc[0, "class_label"]
    if corruption in ("duplicate", "overlap", "label"):
        for name, frame in (("train", train), ("test", test)):
            frame.to_csv(tmp_path / f"{name}.csv", index=False)
            manifest[f"{name}_sha256"] = file_hash(tmp_path / f"{name}.csv")
    (tmp_path / "split_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError): load_verified_splits(tmp_path)
