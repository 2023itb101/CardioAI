"""CPU waveform classifier trained on the original patient partitions."""
import numpy as np
import torch
from torch import nn

from .inference import analyze_ecg, load_cached_ecg


def windows_for_rows(rows):
    """Reconstruct the exact existing detection windows, preserving CSV row order."""
    rows = rows.reset_index(drop=True)
    windows = np.empty((len(rows), 216), dtype=np.float32)
    for record, group in rows.groupby("recording_id", sort=False):
        analysis = analyze_ecg(load_cached_ecg(record))
        if analysis["compatibility_issues"]:
            raise ValueError(analysis["compatibility_issues"])
        segments = analysis["segments"]
        positions = {int(peak): i for i, peak in enumerate(segments.rpeaks)}
        indices = [positions[int(peak)] for peak in group.rpeak_sample]
        windows[group.index] = segments.heartbeats[indices]
    return windows


def make_cnn():
    return nn.Sequential(
        nn.Conv1d(1, 16, 9, padding=4), nn.ReLU(), nn.MaxPool1d(3),
        nn.Conv1d(16, 32, 7, padding=3), nn.ReLU(), nn.MaxPool1d(3),
        nn.Conv1d(32, 48, 5, padding=2), nn.ReLU(),
        nn.AdaptiveAvgPool1d(12), nn.Flatten(), nn.Linear(576, 1),
    )


def waveform_tensor(windows, mean, scale):
    return torch.as_tensor((np.asarray(windows, dtype=np.float32) - mean) / scale)[:, None, :]


def fit_cnn(windows, labels, epochs, seed=42):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    mean, scale = float(windows.mean()), float(windows.std()) or 1.0
    x = waveform_tensor(windows, mean, scale)
    y = torch.tensor(np.asarray(labels), dtype=torch.float32)
    model = make_cnn()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(x)).split(256):
            optimizer.zero_grad()
            error = loss(model(x[indices]).flatten(), y[indices])
            error.backward()
            optimizer.step()
    return model.eval(), mean, scale


def cnn_scores(model, windows, mean, scale):
    with torch.inference_mode():
        batches = waveform_tensor(windows, mean, scale).split(512)
        return torch.cat([model(batch).flatten().sigmoid() for batch in batches]).numpy()


def explain_waveform(model, window, mean, scale, width=18):
    """Score change when replacing each region with the training mean."""
    window = np.asarray(window, dtype=np.float32)
    starts = np.arange(0, len(window), width)
    masked = np.repeat(window[None, :], len(starts), axis=0)
    for row, start in enumerate(starts):
        masked[row, start:start + width] = mean
    original = cnn_scores(model, window[None, :], mean, scale)[0]
    return starts, original - cnn_scores(model, masked, mean, scale)
