import numpy as np
import pandas as pd

from benchmark_adaptive_cnn import add_stress_drift, common_window_metrics


def test_common_metrics_follow_expert_ids_not_detection_samples():
    fixed = pd.DataFrame({
        "recording_id": ["A", "A", "B"], "annotation_index": [0, 1, 0],
        "rpeak_sample": [100, 200, 100], "stage": ["scored"] * 3,
        "class_label": [1, 0, 1], "prediction": [1, 0, 1], "score": [.8, .1, .8],
    })
    adaptive = fixed.copy()
    adaptive.loc[0, ["rpeak_sample", "prediction", "score"]] = [101, 0, .2]
    adaptive.loc[2, "stage"] = "unmatched_expert"
    compared = common_window_metrics(fixed, adaptive)
    assert compared["fixed"]["n_beats"] == compared["adaptive"]["n_beats"] == 2
    assert compared["fixed"]["recall"] == 1
    assert compared["adaptive"]["recall"] == 0


def test_added_drift_preserves_original_sample_grid_and_input():
    original = np.zeros(1440)
    drifted = add_stress_drift(original)
    assert drifted.shape == original.shape
    assert not np.any(original)
    assert np.isclose(drifted[360], .65)
    assert np.isclose(drifted[1080], -.65)
