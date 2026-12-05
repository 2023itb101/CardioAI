"""Checks for the new offline research workflow."""
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from experiment_rl import evaluate, fit_policy
from src.waveform_model import cnn_scores, explain_waveform, fit_cnn


def test_waveform_smoke_learning_and_explanation():
    windows = np.random.default_rng(4).normal(size=(16, 216)).astype(np.float32)
    model, mean, scale = fit_cnn(windows, [0, 1] * 8, 1)
    scores = cnn_scores(model, windows, mean, scale)
    starts, effects = explain_waveform(model, windows[0], mean, scale)
    assert scores.shape == (16,) and np.all((scores >= 0) & (scores <= 1))
    assert len(starts) == len(effects) == 12
    assert np.isfinite(effects).all()


def test_policy_reward_penalizes_switching_and_finds_lower_error():
    states = np.ones(20)
    errors = np.tile([.1, 1., 2.], (20, 1))
    train = [(states, errors)]
    edges, q = fit_policy(train)
    learned = evaluate(train, edges, q, "q_learning")
    fixed = evaluate(train, edges, q, "4")
    assert learned["switches"] == 0
    assert learned["windows"] == 20
    assert learned["rmse_mv"] < fixed["rmse_mv"]


def test_research_demo_cached_record():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "research_demo.py", default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert any("Record 106" in element.value for element in app.subheader)
    assert any("heartbeat" in select.label.lower() for select in app.selectbox)
