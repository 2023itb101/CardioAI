"""Offline NST filter-order replay with two source-disjoint directions."""
import json
from pathlib import Path

import numpy as np

from src.dataset_loader import load_pair
from src.evaluation import OrderComparisonFilter, evaluation_intervals

ORDERS = (2, 4, 6)
LEVELS = (-6, 0, 6, 12, 18, 24)
SWITCH_COST = .05


def episodes(record):
    for level in LEVELS:
        pair = load_pair("data", record, level, "MLII")
        reference, observed, fs = pair.reference, pair.observed, pair.sampling_frequency
        filtered = np.stack([OrderComparisonFilter(fs, order).filter(observed).filtered for order in ORDERS])
        for interval in evaluation_intervals(len(reference), fs):
            if interval["interval_type"] != "noisy":
                continue
            width = int(5 * fs)
            states, errors = [], []
            for start in range(interval["start_sample"], interval["stop_sample"] - width + 1, width):
                sl = slice(start, start + width)
                current = observed[sl]
                states.append(np.log1p(np.mean(np.diff(current) ** 2) * 100))
                errors.append(np.mean((filtered[:, sl] - reference[sl]) ** 2, axis=1))
            if states:
                yield np.array(states), np.array(errors)


def fit_policy(train):
    edges = np.quantile(np.concatenate([states for states, _ in train]), [.25, .5, .75])
    q = np.zeros((4, 4, len(ORDERS)))
    rng = np.random.default_rng(42)
    for iteration in range(55):
        for states, errors in train:
            bins = np.searchsorted(edges, states)
            previous = 3
            for i, state in enumerate(bins):
                action = rng.integers(3) if rng.random() < max(.08, .5 - iteration / 120) else np.argmax(q[state, previous])
                switched = previous != 3 and previous != action
                reward = -np.log1p(errors[i, action]) - SWITCH_COST * switched
                future = np.max(q[bins[i + 1], action]) if i + 1 < len(bins) else 0.0
                q[state, previous, action] += .08 * (reward + .8 * future - q[state, previous, action])
                previous = action
    return edges, q


def evaluate(episodes, edges, q, method):
    errors, rewards, switches = [], [], 0
    for states, loss in episodes:
        previous = 3
        for i, state in enumerate(np.searchsorted(edges, states)):
            if method == "q_learning":
                action = int(np.argmax(q[state, previous]))
            elif method == "quality_rule":
                action = 2 if state == 3 else 1
            else:
                action = ORDERS.index(int(method))
            switched = previous != 3 and previous != action
            errors.append(loss[i, action])
            rewards.append(-np.log1p(loss[i, action]) - SWITCH_COST * switched)
            switches += switched
            previous = action
    return {"windows": len(errors), "rmse_mv": float(np.sqrt(np.mean(errors))),
            "mean_reward": float(np.mean(rewards)), "switches": int(switches)}


def main():
    datasets = {record: list(episodes(record)) for record in ("118", "119")}
    results = []
    for train, test in (("118", "119"), ("119", "118")):
        edges, q = fit_policy(datasets[train])
        for method in ("2", "4", "6", "quality_rule", "q_learning"):
            results.append({"train": train, "test": test, "method": method,
                            **evaluate(datasets[test], edges, q, method)})
    output = Path("results/waveform")
    output.mkdir(parents=True, exist_ok=True)
    (output / "offline_rl.json").write_text(json.dumps(results, indent=2))
    print("Compared five policies in both source-disjoint NST replay directions.")


if __name__ == "__main__":
    main()
