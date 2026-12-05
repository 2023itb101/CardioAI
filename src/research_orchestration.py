"""Local rule-based agent that sequences approved offline ECG tools."""
from pathlib import Path

import numpy as np

from .inference import analyze_ecg, load_cached_ecg, load_selected_model, predict_heartbeats
from .model_training import select_features


def run_record(record, cnn_path=Path("data/waveform_cnn.pt")):
    """Return analysis, scored beats and a trace of routing decisions."""
    return run_input(load_cached_ecg(record), cnn_path)


def run_input(ecg, cnn_path=Path("data/waveform_cnn.pt")):
    """Analyze an acquired ECG through the common input interface."""
    trace = ["Received ECG samples and acquisition metadata."]
    analysis = analyze_ecg(ecg)
    trace.append("Filtered the full recording, detected peaks and extracted complete windows.")
    if analysis["compatibility_issues"] or analysis["quality"]["flatline_detected"]:
        trace.extend(analysis["compatibility_issues"])
        trace.append("Abstained under the input compatibility or flatline rule.")
        return analysis, None, None, trace
    baseline, _ = load_selected_model()
    predictions = predict_heartbeats(analysis, baseline)
    trace.append("Scored features with the frozen Logistic Regression.")
    cnn = None
    if Path(cnn_path).is_file():
        import torch
        from .waveform_model import cnn_scores, make_cnn

        checkpoint = torch.load(cnn_path, map_location="cpu", weights_only=True)
        model = make_cnn()
        model.load_state_dict(checkpoint["state"])
        model.eval()
        cnn = model, checkpoint["mean"], checkpoint["scale"]
        segments = analysis["segments"]
        if not np.array_equal(predictions.rpeak_sample, segments.rpeaks):
            raise ValueError("Feature rows and waveform windows are not aligned.")
        predictions["cnn_score"] = cnn_scores(model, segments.heartbeats, *cnn[1:])
        predictions["cnn_prediction"] = np.where(predictions.cnn_score > .5, "Selected abnormal", "Normal")
        trace.append("Scored the aligned waveform windows with the saved CNN.")
    else:
        trace.append("CNN checkpoint unavailable. Displayed Logistic Regression scores.")
    return analysis, predictions, cnn, trace


def explain_logistic(model, feature_row):
    """Exact additive contributions to the fitted model's log-odds."""
    values = model[:-1].transform(select_features(feature_row))[0]
    classifier = model.named_steps["classifier"]
    return values * classifier.coef_[0], float(classifier.intercept_[0])
