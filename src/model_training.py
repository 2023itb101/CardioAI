"""Leakage-safe baseline pipelines for the fixed Milestone 5 feature schema."""

import json
from pathlib import Path
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .dataset_builder import file_hash, validate_dataset
from .feature_extraction import FEATURE_COLUMNS
from .model_evaluation import classification_metrics


def select_features(frame):
    """Explicit allowlist; never infer predictors from numeric metadata."""
    if frame.columns.duplicated().any() or not set(FEATURE_COLUMNS).issubset(frame.columns):
        raise ValueError("Missing or duplicate predictive feature columns.")
    features = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    FeatureSchema().fit(features)
    return features


class FeatureSchema(TransformerMixin, BaseEstimator):
    """Persist an exact ordered DataFrame contract inside every saved pipeline."""

    def _validate(self, features):
        if not isinstance(features, pd.DataFrame) or list(features.columns) != list(FEATURE_COLUMNS):
            raise ValueError("Supply exactly the 21 ordered predictive features, without metadata.")
        if features.empty or not all(pd.api.types.is_numeric_dtype(t) for t in features.dtypes):
            raise ValueError("Features must be nonempty and numeric; NaN is permitted.")
        if np.isinf(features.to_numpy(dtype=float)).any():
            raise ValueError("Infinite feature values are invalid.")

    def fit(self, X, y=None):
        self._validate(X)
        self.n_features_in_ = len(FEATURE_COLUMNS)
        self.feature_names_in_ = np.array(FEATURE_COLUMNS, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        self._validate(X)
        return X.copy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_.copy()


def load_verified_splits(directory="results/dataset"):
    """Check provenance, exact schema, labels, unique keys and patient membership.

    Never remove duplicates or fill missing values silently. The existing
    dataset validator also checks source identities and annotation-label mapping.
    """
    root = Path(directory)
    columns = json.loads((root / "feature_columns.json").read_text(encoding="utf-8"))
    if columns != list(FEATURE_COLUMNS):
        raise ValueError("Exported feature ordering differs from the 21-feature definition.")
    manifest = json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("split_performed") or manifest.get("mode") != "patient_holdout":
        raise ValueError("A completed original patient holdout is required.")
    frames = []
    for name in ("train", "test"):
        path = root / f"{name}.csv"
        if file_hash(path) != manifest[f"{name}_sha256"]:
            raise ValueError("Split hash mismatch; do not silently change the fixed dataset.")
        frame = pd.read_csv(path, dtype={"recording_id": str})
        validate_dataset(frame)
        if set(frame.class_label) != {0, 1}:
            raise ValueError("Both classes are required in the original split.")
        counts = {str(k): int(v) for k, v in frame.class_label.value_counts().items()}
        if (len(frame) != manifest[f"{name}_rows"] or counts != manifest[f"{name}_class_counts"]
                or sorted(frame.patient_id.unique()) != manifest[f"{name}_patients"]
                or sorted(frame.recording_id.unique()) != manifest[f"{name}_records"]):
            raise ValueError("Split counts or membership differ from the manifest.")
        select_features(frame)
        frames.append(frame)
    train, test = frames
    if set(train.patient_id) & set(test.patient_id):
        raise ValueError("Training and test patients overlap.")
    validate_dataset(pd.concat(frames, ignore_index=True))
    return train, test, manifest


def make_models(*, trees=100, jobs=4):
    """Fixed, modest baselines; no hyperparameter search or test-set tuning."""
    if isinstance(trees, bool) or not isinstance(trees, int) or trees < 1:
        raise ValueError("trees must be a positive integer.")
    models = {}
    classifiers = {"dummy_majority": DummyClassifier(strategy="most_frequent", random_state=42)}
    for balanced in (False, True):
        suffix = "balanced" if balanced else "unweighted"
        weight = "balanced" if balanced else None
        classifiers[f"logistic_{suffix}"] = LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=3000, class_weight=weight, random_state=42)
        classifiers[f"forest_{suffix}"] = RandomForestClassifier(
            n_estimators=trees, max_depth=16, min_samples_leaf=2,
            max_features="sqrt", class_weight=weight, n_jobs=jobs, random_state=42)
    for name, classifier in classifiers.items():
        steps = [("schema", FeatureSchema()),
                 ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        if name.startswith("logistic"):
            steps.append(("scaler", StandardScaler()))
        models[name] = Pipeline([*steps, ("classifier", classifier)])
    return models


def smoke_sample(frame, *, per_patient=80):
    """Deterministic training-only sample; retain small patients without duplication."""
    if isinstance(per_patient, bool) or not isinstance(per_patient, int) or per_patient < 1:
        raise ValueError("per_patient must be a positive integer.")
    return pd.concat([group.sample(n=min(per_patient, len(group)), random_state=42)
                      for _, group in frame.groupby("patient_id", sort=True)], ignore_index=True)


def grouped_folds(frame, *, max_folds=5):
    """First feasible 5..2 fold SGKF, using class presence alone for feasibility."""
    if isinstance(max_folds, bool) or not isinstance(max_folds, int) or max_folds < 2:
        raise ValueError("At least two folds are required.")
    if frame.empty or frame[["patient_id", "class_label"]].isna().any().any():
        raise ValueError("Nonempty, complete patient groups and binary labels are required.")
    y, groups = frame.class_label.to_numpy(), frame.patient_id.to_numpy()
    if set(y) != {0, 1}:
        raise ValueError("Both binary classes are required for grouped CV.")
    for count in range(min(max_folds, len(set(groups))), 1, -1):
        splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=42)
        folds = list(splitter.split(np.zeros((len(y), 1)), y, groups))
        if all(set(y[a]) == set(y[b]) == {0, 1} for a, b in folds):
            for a, b in folds:
                if set(groups[a]) & set(groups[b]):
                    raise ValueError("Patient overlap within a CV fold.")
            return folds
    raise ValueError("No feasible grouped CV with both classes in each fold; never use beat-wise CV.")


def fit_timed(model, X, y):
    """Treat solver nonconvergence as an error rather than publishing silently."""
    start = perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, y)
    return perf_counter() - start


def cross_validate_models(frame, models, *, max_folds=5):
    """Clone the entire pipeline per fold, keeping imputation/scaling fold-local."""
    X, y = select_features(frame), frame.class_label.to_numpy()
    folds = grouped_folds(frame, max_folds=max_folds)
    rows, audit = [], []
    for number, (a, b) in enumerate(folds, 1):
        audit.append({"fold": number, "train_patients": sorted(frame.iloc[a].patient_id.unique()),
                      "validation_patients": sorted(frame.iloc[b].patient_id.unique()),
                      "train_rows": len(a), "validation_rows": len(b), "patient_overlap": 0,
                      "entirely_missing_training_features": X.iloc[a].columns[X.iloc[a].isna().all()].tolist()})
        for name, prototype in models.items():
            model = clone(prototype)
            elapsed = fit_timed(model, X.iloc[a], y[a])
            start = perf_counter()
            predicted = model.predict(X.iloc[b])
            scores = model.predict_proba(X.iloc[b])[:, 1]
            inference = perf_counter() - start
            metrics = classification_metrics(y[b], predicted, scores)
            rows.append({"model": name, "fold": number, "training_seconds": elapsed,
                         "inference_seconds": inference, **{k: v for k, v in metrics.items() if k != "confusion_matrix"}})
    results = pd.DataFrame(rows)
    summary = results.groupby("model", sort=True)[["f1", "balanced_accuracy", "average_precision"]].agg(["mean", "std"])
    summary.columns = ["cv_" + "_".join(column) for column in summary.columns]
    summary = summary.reset_index()
    # Dummy is a reference, not one of the four candidate configurations.
    candidates = summary.loc[summary.model != "dummy_majority"].sort_values(
        ["cv_f1_mean", "cv_balanced_accuracy_mean", "cv_average_precision_mean", "model"],
        ascending=[False, False, False, True])
    if candidates.empty:
        raise ValueError("At least one non-dummy configuration is required.")
    return results, summary, str(candidates.iloc[0].model), audit


def save_and_verify(model, path, X):
    """Persist trusted local artifacts and verify full predictions/probabilities."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    restored = joblib.load(path)
    np.testing.assert_array_equal(model.predict(X), restored.predict(X))
    # Parallel tree accumulation can differ at machine precision across calls.
    np.testing.assert_allclose(model.predict_proba(X), restored.predict_proba(X), rtol=0, atol=1e-14)
    return file_hash(path)
