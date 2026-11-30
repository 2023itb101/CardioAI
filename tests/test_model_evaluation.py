"""Known confusion counts, undefined subgroup metrics and alignment checks."""

import numpy as np
import pandas as pd
import pytest

from src.model_evaluation import classification_metrics, subgroup_metrics


def test_known_metrics():
    result = classification_metrics([0, 0, 0, 1, 1, 1], [0, 0, 1, 0, 1, 1], [.1, .2, .7, .3, .8, .9])
    for name in ("accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "macro_f1"):
        assert result[name] == pytest.approx(2 / 3)
    assert result["confusion_matrix"] == [[2, 1], [1, 2]]
    assert result["auroc"] == pytest.approx(8 / 9)
    assert result["average_precision"] == pytest.approx((1 + 1 + .75) / 3)


def test_majority_baseline():
    result = classification_metrics([0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0])
    assert result["accuracy"] == .75
    assert result["balanced_accuracy"] == .5
    assert result["f1"] == result["precision"] == result["recall"] == 0
    assert result["specificity"] == 1
    assert result["auroc"] == .5
    assert result["average_precision"] == .25


@pytest.mark.parametrize("truth,missing", [([0, 0], "recall"), ([1, 1], "specificity")])
def test_single_class_is_explicit(truth, missing):
    result = classification_metrics(truth, truth, [.2, .7])
    assert result[missing] is None
    for name in ("balanced_accuracy", "auroc", "average_precision"):
        assert result[name] is None


@pytest.mark.parametrize("truth,prediction,scores", [([], [], []), ([0], [0, 1], [.2]),
    ([2], [0], [.2]), ([0], [2], [.2]), ([0], [0], [np.nan]), ([0], [0], [np.inf]),
    ([0], [0], [-.1]), ([0], [0], [1.1]), ([[0]], [[0]], [[.2]])])
def test_invalid_metrics_input(truth, prediction, scores):
    with pytest.raises(ValueError):
        classification_metrics(truth, prediction, scores)


def test_subgroups_preserve_original_position_with_nonstandard_index():
    frame = pd.DataFrame({"patient_id": ["a", "b", "a", "b"],
                          "annotation_symbol": ["N", "V", "V", "N"], "class_label": [0, 1, 1, 0]}, index=[9, 3, 8, 1])
    patients, symbols = subgroup_metrics(frame, np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]), "demo")
    assert patients.set_index("patient_id").loc["a", "accuracy"] == 1
    assert patients.set_index("patient_id").loc["b", "accuracy"] == 0
    assert symbols.set_index("annotation_symbol").loc["N", "binary_target_recall"] == .5
    assert symbols.set_index("annotation_symbol").loc["V", "binary_target_recall"] == .5
    assert symbols.n_beats.sum() == patients.n_beats.sum() == 4


def test_symbol_label_inconsistency_rejected():
    frame = pd.DataFrame({"patient_id": ["a", "b"], "annotation_symbol": ["N", "N"], "class_label": [0, 1]})
    with pytest.raises(ValueError, match="one target"):
        subgroup_metrics(frame, [0, 1], [.1, .9], "demo")
