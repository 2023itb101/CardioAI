"""Binary heartbeat metrics: abnormal=1, normal=0; no clinical claims."""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, roc_auc_score)


def classification_metrics(truth, prediction, scores):
    """Undefined class-conditional rates/AUC/AP are None, not invented values.

    Precision/F1 use zero when no positive predictions exist. Balanced accuracy,
    AUROC and AP require both true classes for comparable subgroup reporting.
    """
    truth, prediction, scores = [np.asarray(x) for x in (truth, prediction, scores)]
    if (truth.ndim != 1 or prediction.shape != truth.shape or scores.shape != truth.shape
            or len(truth) == 0 or not np.isin(truth, [0, 1]).all()
            or not np.isin(prediction, [0, 1]).all()
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Nonempty aligned binary labels and finite probabilities in [0,1] are required.")
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(truth, prediction, labels=[0, 1]).ravel())
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    both = sensitivity is not None and specificity is not None
    return {"n_beats": len(truth), "normal_beats": tn + fp, "abnormal_beats": tp + fn,
            "accuracy": float(accuracy_score(truth, prediction)),
            "balanced_accuracy": (sensitivity + specificity) / 2 if both else None,
            "precision": float(precision_score(truth, prediction, zero_division=0)),
            "recall": sensitivity, "specificity": specificity,
            "f1": float(f1_score(truth, prediction, zero_division=0)),
            "macro_f1": float(f1_score(truth, prediction, labels=[0, 1], average="macro", zero_division=0)),
            "auroc": float(roc_auc_score(truth, scores)) if both else None,
            "average_precision": float(average_precision_score(truth, scores)) if both else None,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "confusion_matrix": [[tn, fp], [fn, tp]]}


def subgroup_metrics(frame, predictions, scores, model_name):
    """Patient metrics and symbol-conditional correct binary classification rate.

    For symbol N this rate is specificity; for included abnormal symbols it is
    sensitivity. These are not multiclass symbol-recognition recalls.
    """
    classification_metrics(frame.class_label, predictions, scores)
    work = frame.reset_index(drop=True).copy()
    work["prediction"], work["score"] = predictions, scores
    patients, symbols = [], []
    for patient, subset in work.groupby("patient_id", sort=True):
        metrics = classification_metrics(subset.class_label, subset.prediction, subset.score)
        patients.append({"model": model_name, "patient_id": patient,
                         **{k: v for k, v in metrics.items() if k != "confusion_matrix"}})
    for symbol, subset in work.groupby("annotation_symbol", sort=True):
        labels = subset.class_label.unique()
        if len(labels) != 1:
            raise ValueError("Each annotation symbol must map to one target.")
        correct = int(subset.prediction.eq(subset.class_label).sum())
        symbols.append({"model": model_name, "annotation_symbol": symbol, "class_label": int(labels[0]),
                        "n_beats": len(subset), "correct_binary_predictions": correct,
                        "binary_target_recall": correct / len(subset)})
    return pd.DataFrame(patients), pd.DataFrame(symbols)
