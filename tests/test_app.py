"""AppTest exercises real page rendering and session-local analysis controls."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.inference import ECGInput, analyze_ecg

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def launch(page="Project Overview"):
    app = AppTest.from_file(APP, default_timeout=20).run()
    if page != "Project Overview": app.selectbox(key="page").select(page).run()
    assert not app.exception
    return app


def test_overview_uses_saved_counts_and_disclaimer():
    app = launch()
    assert "ECG Intelligence Research Platform" in app.title[0].value
    assert any("100,397" == metric.value for metric in app.metric)
    assert any("Research prototype" in message.value for message in app.warning)


@pytest.mark.parametrize("page", ["ECG Signal Analysis", "Heartbeat Classification", "Research Limitations and Future Scope"])
def test_pages_render_without_processing(page):
    app = launch(page)
    assert "analysis" not in app.session_state


@pytest.mark.parametrize("experiment", ["Synthetic filtration", "Real ECG filtration", "R-peak validation", "Dataset and split", "Baseline models"])
def test_saved_experiments_and_negative_findings(experiment):
    app = launch("Experimental Results")
    app.selectbox(key="experiment").select(experiment).run()
    assert not app.exception
    messages = " ".join(message.value for message in app.warning)
    for text in ["9/24", "14/24", "0.55%", "4.68%", "Lower abnormal-beat retention"]:
        assert text in messages


def test_cached_analysis_classification_and_interval_changes():
    app = launch("ECG Signal Analysis")
    app.button(key="analyze").click().run()
    assert not app.exception
    before = app.session_state["analysis"]["processing_seconds"]
    app.slider(key="view_start").set_value(10.).run()
    assert not app.exception
    assert app.session_state["analysis"]["processing_seconds"] == before
    app.selectbox(key="page").select("Heartbeat Classification").run()
    app.button(key="classify").click().run()
    assert not app.exception
    predicted = app.session_state["predictions"]
    assert len(predicted) == len(app.session_state["analysis"]["features"])
    assert predicted.abnormal_score.between(0, 1).all()
    app.button(key="clear_analysis").click().run()
    assert "analysis" not in app.session_state and "predictions" not in app.session_state


def test_notch_allows_analysis_but_disables_classifier():
    app = launch("Heartbeat Classification")
    app.segmented_control(key="notch").set_value("50 Hz").run()
    app.button(key="analyze").click().run()
    assert not app.exception
    assert app.button(key="classify").disabled
    assert any("notch disabled" in message.value for message in app.warning)


def test_missing_upload_is_meaningful_error():
    app = launch("ECG Signal Analysis")
    app.segmented_control(key="source").set_value("CSV upload").run()
    app.button(key="analyze").click().run()
    assert not app.exception
    assert any("upload a valid CSV" in message.value for message in app.error)


def test_incomplete_peaks_page_is_safe():
    app = launch("ECG Signal Analysis")
    app.session_state["analysis"] = analyze_ecg(ECGInput(np.zeros(3600), 360, "flat", "MLII", "mV", True))
    app.run()
    assert not app.exception
    assert any("No complete heartbeat" in message.value for message in app.info)


def test_missing_saved_results_remain_usable(tmp_path):
    source = f"import app\nfrom pathlib import Path\napp.ROOT = Path({str(tmp_path)!r})\napp.main()"
    app = AppTest.from_string(source, default_timeout=20).run()
    assert not app.exception
    assert any("Saved result unavailable" in row.value for row in app.warning)


def test_missing_model_is_visible_error(monkeypatch):
    import src.inference as inference
    def missing(*args, **kwargs):
        raise FileNotFoundError("test missing selected pipeline")
    # Clear the shared resource so this exercises the loader, not a prior hit.
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setattr(inference, "load_selected_model", missing)
    app = launch("Heartbeat Classification")
    app.button(key="analyze").click().run()
    app.button(key="classify").click().run()
    assert not app.exception
    assert any("Saved model unavailable" in row.value for row in app.error)
