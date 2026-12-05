"""Compare a CNN and logistic baseline on the fixed patient-disjoint split."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.inference import load_selected_model
from src.model_evaluation import classification_metrics, subgroup_metrics
from src.model_training import grouped_folds, load_verified_splits, make_models, select_features
from src.waveform_model import cnn_scores, fit_cnn, windows_for_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train, test, _ = load_verified_splits()
    output = Path("results/waveform/smoke" if args.smoke else "results/waveform")
    output.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        train = train.groupby(["recording_id", "class_label"]).head(12).reset_index(drop=True)
        test = test.groupby(["recording_id", "class_label"]).head(12).reset_index(drop=True)
    x = windows_for_rows(train)
    y = train.class_label.to_numpy()
    features = select_features(train)
    epochs = 1 if args.smoke else 7
    cv = []
    for fold, (fit, valid) in enumerate(grouped_folds(train, max_folds=2 if args.smoke else 5), 1):
        cnn, mean, scale = fit_cnn(x[fit], y[fit], epochs)
        logistic = make_models()["logistic_unweighted"].fit(features.iloc[fit], y[fit])
        for name, scores in (
            ("cnn", cnn_scores(cnn, x[valid], mean, scale)),
            ("logistic", logistic.predict_proba(features.iloc[valid])[:, 1]),
        ):
            cv.append({"fold": fold, "model": name,
                       **classification_metrics(y[valid], scores > .5, scores)})
        print(f"Completed training fold {fold}", flush=True)
    pd.DataFrame(cv).to_csv(output / "cross_validation.csv", index=False)
    selection = pd.DataFrame(cv).groupby("model").f1.mean().to_dict()
    selected = max(selection, key=lambda name: (selection[name], name == "logistic"))
    (output / "selection.json").write_text(json.dumps(
        {"selected": selected, "mean_grouped_f1": selection, "smoke": args.smoke}, indent=2))
    if args.smoke:
        return
    cnn, mean, scale = fit_cnn(x, y, epochs)
    model_path = Path("data/waveform_cnn.pt")
    torch.save({"state": cnn.state_dict(), "mean": mean, "scale": scale}, model_path)
    logistic, _ = load_selected_model()
    runs = {
        "cnn": cnn_scores(cnn, windows_for_rows(test), mean, scale),
        "logistic": logistic.predict_proba(select_features(test))[:, 1],
    }
    summary = {}
    for name, scores in runs.items():
        predictions = scores > .5
        summary[name] = classification_metrics(test.class_label, predictions, scores)
        patients, symbols = subgroup_metrics(test, predictions, scores, name)
        patients.to_csv(output / f"{name}_patients.csv", index=False)
        symbols.to_csv(output / f"{name}_symbols.csv", index=False)
        print(name, {key: round(summary[name][key], 4) for key in ("accuracy", "recall", "f1")})
    (output / "holdout.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
