"""CardioAI local research dashboard. Run: python -m streamlit run app.py."""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_split import MITDB_RECORDS
from src.feature_extraction import FEATURE_COLUMNS
from src.inference import (analyze_ecg, csv_input, load_cached_ecg, load_selected_model,
                           predict_heartbeats, read_csv_table, waveform_window)

ROOT = Path(__file__).resolve().parent
PAGES = ["Project Overview", "ECG Signal Analysis", "Heartbeat Classification",
         "Experimental Results", "Research Limitations and Future Scope"]


def signature(path):
    status = Path(path).stat()
    return status.st_mtime_ns, status.st_size


@st.cache_resource(max_entries=1, show_spinner=False)
def cached_model(model_stamp, metadata_stamp):
    return load_selected_model(ROOT / "models")


@st.cache_data(max_entries=32, show_spinner=False)
def saved_file(relative_path, stamp):
    path = ROOT / relative_path
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return pd.read_csv(path)


def result_file(relative_path):
    """Missing artifacts disable only the relevant panel, not the entire app."""
    try:
        return saved_file(relative_path, signature(ROOT / relative_path))
    except (OSError, ValueError, KeyError) as error:
        st.warning(f"Saved result unavailable: {relative_path}. {error}")
        return None


@st.cache_data(max_entries=2, show_spinner=False)
def analyze_cached(record, source_stamps, notch, adc_limits):
    return analyze_ecg(load_cached_ecg(record, ROOT / "data/mitdb/1.0.0"), notch=notch, adc_limits=adc_limits)


def metrics(items):
    with st.container(horizontal=True):
        for label, value in items:
            st.metric(label, value, border=True)


def table(frame, label, **kwargs):
    st.dataframe(frame, hide_index=True, alt=label, **kwargs)


def stored_image(relative, label):
    path = ROOT / relative
    if path.is_file():
        st.image(str(path), width="stretch", alt=label)
    else:
        st.info(f"Saved figure unavailable: {relative}")


def overview():
    st.subheader("An auditable path from ECG to heartbeat labels")
    st.caption("Offline analysis · locally cached reference data · patient-separated evaluation")
    data = result_file("results/dataset/dataset_summary.json")
    ml = result_file("results/ml/evaluation_summary.json")
    if data is not None:
        metrics([("Labeled heartbeats", f"{data['heartbeat_count']:,}"),
                 ("Predictive features", data['feature_count']), ("Dataset patients", data['patient_count'])])
    with st.container(border=True):
        st.markdown("**Implemented architecture**")
        st.graphviz_chart('digraph { rankdir=LR; node [shape=box, style="rounded", color="#176B82"]; '
                          '"ECG acquisition" -> Filtration -> "R-peak detection" -> Segmentation -> '
                          '"Feature extraction" -> "Machine learning" -> Evaluation; }')
        st.caption("ECG acquisition → Filtration → R-peak detection → Segmentation → Feature extraction → Machine learning → Evaluation")
    if ml is not None:
        chosen = next(row for row in ml["results"] if row["model"] == ml["selected_model"])
        metrics([("Selected configuration", ml["selected_model"].replace("_", " ")),
                 ("Patient-grouped CV F1", f"{chosen['cv_f1_mean']:.4f} ± {chosen['cv_f1_std']:.4f}"),
                 ("Held-out abnormal F1", f"{chosen['f1']:.4f}")])
        st.caption(f"{ml['train_patients']} training / {ml['evaluation_patients']} test patients. "
                   "Metrics describe matched, eligible windows; they are not all-beat ECG performance.")
    st.markdown("Start with **ECG Signal Analysis** to inspect a cached MLII record or a local CSV. "
                "**Heartbeat Classification** applies the saved pipeline only when acquisition settings are compatible. "
                "**Experimental Results** presents the saved experiments, including negative findings.")
    st.info("Proposed future work: adaptive preprocessing, explainable AI, agentic orchestration, "
            "personalized cardiovascular risk prediction and reinforcement learning. These modules are not implemented.")


def input_controls():
    st.caption("Full-record offline processing runs only when Analyze ECG is pressed. "
               "CSV content stays in this browser session's server memory; it is not saved or sent to external services.")
    source = st.segmented_control("ECG source", ["Cached MIT-BIH", "CSV upload"], default="Cached MIT-BIH", key="source")
    ecg, record = None, None
    if source == "Cached MIT-BIH":
        directory = ROOT / "data/mitdb/1.0.0"
        records = [name for name in MITDB_RECORDS if (directory / f"{name}.hea").is_file()]
        if records:
            record = st.selectbox("Recording", records, index=records.index("118") if "118" in records else 0, key="record")
            st.caption("Original reference ECG · MLII selected by name · 360 Hz · mV. "
                       "Records without MLII are refused; no alternate lead or network download is used.")
        else:
            st.info("No original recordings cached locally. Use a CSV or run the documented dataset download command separately.")
    elif source == "CSV upload":
        upload = st.file_uploader("Single-channel ECG CSV", type="csv", max_upload_size=20, key="upload")
        header = st.checkbox("First data row contains column names", value=True, key="header")
        skip = st.number_input("Rows to skip before header/data", min_value=0, max_value=100, value=0, key="skip")
        fs = st.number_input("Sampling frequency (Hz)", min_value=1.0, value=360.0, key="fs")
        lead = st.selectbox("Lead", ["Unknown", "MLII", "Other"], key="lead")
        units = st.selectbox("Amplitude units", ["Unknown", "mV", "V", "ADC counts"], key="units")
        confirmed = st.checkbox("I confirm this is raw, unfiltered ECG with the stated lead, sampling frequency and calibrated units", key="confirmed")
        if upload is not None:
            try:
                parsed = read_csv_table(upload.getvalue(), header=header, skip_rows=int(skip))
                column = st.selectbox("ECG amplitude column", list(parsed.columns), key="column")
                ecg = csv_input(parsed, column, fs, lead=lead, amplitude_unit=units, confirmed=confirmed)
                st.caption(f"{len(ecg.samples):,} samples · {len(ecg.samples) / fs:.2f} s · {units}. "
                           "Samples must be uniformly spaced at the supplied frequency. Rows are never silently dropped or interpolated.")
            except ValueError as error:
                st.error(str(error))
        st.info("CSV acquisition metadata is user-declared and cannot be independently verified. "
                "Only confirmed raw MLII / 360 Hz / mV input can be scored; external-device performance is unvalidated.")
    notch_label = st.segmented_control("Mains notch", ["Off", "50 Hz", "60 Hz"], default="Off", key="notch")
    notch = {"Off": None, "50 Hz": 50, "60 Hz": 60}.get(notch_label)
    st.caption("DC power does not eliminate environmental mains interference. Notch filtering is optional; "
               "enabling it makes analysis incompatible with the saved classifier's training configuration.")
    adc_limits = None
    if st.checkbox("ADC limits are known in the selected amplitude units", key="adc_known"):
        low = st.number_input("Lower ADC limit", value=-5.0, key="adc_low")
        high = st.number_input("Upper ADC limit", value=5.0, key="adc_high")
        adc_limits = (low, high)
    with st.container(horizontal=True):
        run = st.button("Analyze ECG", type="primary", key="analyze")
        clear = st.button("Clear session analysis", key="clear_analysis")
    if clear:
        st.session_state.pop("analysis", None)
        st.session_state.pop("predictions", None)
    if run:
        st.session_state.pop("analysis", None)
        st.session_state.pop("predictions", None)
        try:
            with st.spinner("Analyzing the full recording locally…"):
                if source == "Cached MIT-BIH" and record:
                    stamps = tuple(signature(ROOT / f"data/mitdb/1.0.0/{record}.{ext}") for ext in ("hea", "dat", "atr"))
                    analysis = analyze_cached(record, stamps, notch, adc_limits)
                elif source == "CSV upload" and ecg is not None:
                    # Deliberately session-only: uploaded ECG never enters a global data cache.
                    analysis = analyze_ecg(ecg, notch=notch, adc_limits=adc_limits)
                else:
                    raise ValueError("Select a cached recording or upload a valid CSV first.")
                st.session_state.analysis = analysis
        except (OSError, ValueError, RuntimeError, IndexError) as error:
            st.error(f"Unable to analyze ECG: {error}")
    return st.session_state.get("analysis")


def signal_view(analysis):
    fs = analysis["sampling_frequency"]
    duration = len(analysis["raw"]) / fs
    st.divider()
    st.subheader(f"Last completed analysis · {analysis['recording_id']}")
    st.caption(f"{analysis['source']} · {analysis['lead']} · {fs:g} Hz · {analysis['amplitude_unit']} · "
               f"{duration:.2f} s · full-record processing {analysis['processing_seconds']:.3f} s. "
               "Changed input controls take effect only after Analyze ECG.")
    metrics([("Detected R-peaks", len(analysis["rpeaks"])), ("Complete segments", len(analysis["features"])),
             ("Boundary windows skipped", analysis["segments"].skipped_boundary_count)])
    start = st.slider("View start (seconds)", min_value=0.0, max_value=max(.01, duration - .01), value=0.0, key="view_start")
    width = st.number_input("View duration (seconds)", min_value=.1, max_value=max(.1, duration), value=min(10., max(.1, duration)), key="view_width")
    waveform, peaks = waveform_window(analysis, start, width)
    melted = waveform.melt("time_seconds", var_name="signal", value_name="amplitude")
    lines = alt.Chart(melted).mark_line(strokeWidth=1.2).encode(
        x=alt.X("time_seconds:Q", title="Recording time (s)"), y=alt.Y("amplitude:Q", title=analysis["amplitude_unit"]),
        color="signal:N", tooltip=["time_seconds:Q", "amplitude:Q", "signal:N"])
    markers = alt.Chart(peaks).mark_point(shape="triangle-down", color="#C66A3C", size=60).encode(x="time_seconds:Q", y="amplitude:Q")
    st.altair_chart((lines + markers).properties(height=300), alt="Raw and filtered ECG with detected R-peak markers")
    st.caption("Markers use full-record sample indices. Large display windows are subsampled for plotting only; analysis is unchanged.")
    spectrum = pd.DataFrame({"frequency_hz": analysis["frequency"], "raw": analysis["raw_psd"], "filtered": analysis["filtered_psd"]})
    spectrum = spectrum.melt("frequency_hz", var_name="signal", value_name="power").query("power > 0")
    chart = alt.Chart(spectrum).mark_line().encode(x=alt.X("frequency_hz:Q", title="Frequency (Hz)"),
        y=alt.Y("power:Q", scale=alt.Scale(type="log"), title=f"PSD ({analysis['amplitude_unit']}²/Hz)"), color="signal:N")
    st.altair_chart(chart.properties(height=230), alt="Full-record raw and filtered Welch power spectral density")
    st.subheader("Signal quality and RR variability")
    q = analysis["quality"]
    if q["flatline_detected"] or q["excessive_amplitude_variation"] or q["clipping_detected"]:
        st.warning("Engineering quality flags were raised. These heuristics are not clinically validated, and classifier scores may be unreliable.")
    table(pd.DataFrame({"indicator": list(q), "value": [str(v) for v in q.values()]}), "Signal quality indicators")
    st.caption("Clipping is unknown unless ADC limits are supplied. Quality flags do not diagnose physiology.")
    table(pd.DataFrame({"measure": list(analysis["variability"]), "value": [str(v) for v in analysis["variability"].values()]}), "Unvalidated recording-level RR variability")
    st.caption("These are unvalidated RR intervals, not normal-to-normal clinical HRV. Short durations and ectopic/artifact intervals limit interpretation.")
    if len(analysis["rr_ms"]):
        bins, edges = np.histogram(analysis["rr_ms"], bins=30)
        st.bar_chart(pd.DataFrame({"RR interval (ms)": (edges[:-1] + edges[1:]) / 2, "count": bins}), x="RR interval (ms)", y="count", alt="RR interval distribution")
    else:
        st.info("Insufficient detected peaks for RR intervals.")
    if len(analysis["features"]):
        beat = st.selectbox("Heartbeat segment", range(len(analysis["features"])), format_func=lambda i: f"Beat {i + 1} · sample {analysis['segments'].rpeaks[i]}", key="segment")
        st.line_chart(pd.DataFrame({"relative_time_ms": analysis["segments"].relative_time_seconds * 1000,
                                   "amplitude": analysis["segments"].heartbeats[beat]}), x="relative_time_ms", y="amplitude", alt="Individual heartbeat around detected R peak")
        st.caption("Default window: 200 ms before / 400 ms after. Fixed QRS-region energy is not clinical QRS duration.")
        table(analysis["features"].iloc[[beat]], "Selected heartbeat metadata and 21 features")
        table(analysis["features"].head(100), "First 100 extracted heartbeat feature rows")
    else:
        st.info(f"No complete heartbeat segments. Detector status: {analysis['detection_status']}.")


def classification_view(analysis):
    st.divider()
    st.subheader(f"Classification · last completed analysis: {analysis['recording_id']}")
    st.caption("The saved pipeline imputes missing features and scales using training-fitted parameters only. "
               "Scores are classifier outputs, not future cardiovascular risk probabilities.")
    quality = analysis["quality"]
    if quality["flatline_detected"] or quality["excessive_amplitude_variation"] or quality["clipping_detected"]:
        st.warning("Signal quality flags were raised. Classifier scores may be unreliable; these flags are not clinical validation.")
    issues = analysis["compatibility_issues"]
    if issues:
        st.warning("Classification unavailable. " + " ".join(issues))
    if st.button("Classify heartbeats", disabled=bool(issues), key="classify"):
        try:
            model, _ = cached_model(signature(ROOT / "models/selected_model.joblib"), signature(ROOT / "models/model_metadata.json"))
            st.session_state.predictions = predict_heartbeats(analysis, model)
        except (OSError, ValueError, RuntimeError, KeyError, EOFError) as error:
            st.session_state.pop("predictions", None)
            st.error(f"Saved model unavailable or incompatible: {error}. Restore the verified Milestone 6 model and metadata.")
    predictions = st.session_state.get("predictions")
    classified = 0 if predictions is None else len(predictions)
    metrics([("Detected", len(analysis["rpeaks"])), ("Segmented", len(analysis["features"])),
             ("Classified", classified), ("Unclassified detections", len(analysis["rpeaks"]) - classified)])
    st.caption(f"{analysis['segments'].skipped_boundary_count} incomplete boundary windows excluded. "
               "Other unclassified windows are pending scoring or blocked by compatibility. "
               "No expert annotation gating occurs for inference: paced, unknown or unmatched events cannot automatically be excluded. "
               "This population differs from the retrospectively matched evaluation cohort.")
    if predictions is not None:
        st.warning("Predicted Normal means the model's N-like heartbeat class, not a healthy patient. "
                   "No diagnosis, treatment recommendation or medical advice is provided.")
        distribution = predictions.predicted_class.value_counts().rename_axis("class").reset_index(name="count")
        st.bar_chart(distribution, x="class", y="count", alt="Predicted normal and selected-abnormal heartbeat distribution")
        table(predictions.head(200), "First 200 heartbeat predictions and abnormal-class scores")
        index = st.selectbox("Inspect classified heartbeat", range(len(predictions)), key="prediction_index")
        row = predictions.iloc[index]
        metrics([("Predicted class", row.predicted_class), ("Abnormal-class score", f"{row.abnormal_score:.4f}")])
        table(analysis["features"].iloc[[index]][list(FEATURE_COLUMNS)].T.reset_index().rename(columns={"index": "feature", index: "value"}), "Selected heartbeat predictive feature values")


def negative_findings():
    benchmark = result_file("results/benchmark/measurements.csv")
    if benchmark is not None:
        noisy = benchmark.loc[(benchmark.scope == "pooled") & (benchmark.interval_type == "noisy")]
        for order, group in noisy.groupby("order"):
            st.warning(f"SNR degradation: {(group.snr_improvement_db < 0).sum()}/{len(group)} noisy cases for filter order {order}.")
    peaks = result_file("results/rpeaks/summary.json")
    if peaks is not None:
        st.warning(f"R-peak F1 degradation: {peaks['worsened_cases']}/{len(peaks['case_changes'])} noisy cases after filtering.")
    summary = result_file("results/ml/evaluation_summary.json")
    if summary is not None:
        patient = result_file("results/ml/per_patient_metrics.csv")
        symbols = result_file("results/ml/per_annotation_metrics.csv")
        if patient is not None:
            row = patient.loc[(patient.model == summary["selected_model"]) & (patient.patient_id == "mitdb_subject_212")]
            if not row.empty: st.warning(f"Patient 212 sensitivity: {row.iloc[0].recall:.2%}. Pooled metrics conceal substantial patient failures.")
        if symbols is not None:
            row = symbols.loc[(symbols.model == summary["selected_model"]) & (symbols.annotation_symbol == "R")]
            if not row.empty: st.warning(f"R-symbol binary recall: {row.iloc[0].binary_target_recall:.2%} (not arrhythmia-subtype prediction).")
    coverage = result_file("results/dataset/coverage_by_class.csv")
    if coverage is not None:
        rates = coverage.set_index("class_label").retention_coverage
        st.warning(f"Lower abnormal-beat retention: {rates.loc[1]:.4%} abnormal versus {rates.loc[0]:.4%} N in the eligible source cohort. Selection bias remains.")


def experiments():
    st.subheader("Saved experiments, including negative results")
    st.caption("Read-only results from completed experiments. This page does not rerun benchmarks, regenerate datasets or train models.")
    negative_findings()
    experiment = st.selectbox("Experiment", ["Synthetic filtration", "Real ECG filtration", "R-peak validation", "Dataset and split", "Baseline models"], key="experiment")
    if experiment == "Synthetic filtration":
        result = result_file("results/metrics.json")
        if result is not None:
            table(pd.DataFrame({k: v for k, v in result["metrics_interior"].items() if isinstance(v, dict)}).T,
                  "Saved synthetic interior reference metrics")
            st.caption(f"Synthetic reference evaluation excludes {result['metrics_interior']['excluded_seconds_each_edge']} seconds at each edge. Not a clinical recording.")
    elif experiment == "Real ECG filtration":
        result = result_file("results/benchmark/measurements.csv")
        if result is not None:
            table(result.loc[result.scope == "pooled"], "Saved pooled noisy and noise-free filter benchmarks")
        st.caption("NST primarily tests electrode-motion contamination using only two underlying references. "
                   "Reference-based SNR includes baseline/DC error; improvement is not guaranteed.")
    elif experiment == "R-peak validation":
        result = result_file("results/rpeaks/metrics.csv")
        if result is not None: table(result.loc[result.scope.isin(["full", "pooled"])], "Saved raw and filtered R-peak validation metrics")
        st.caption("Expert beat matching is one-to-one at 150 ms tolerance. Detection performance is separate from conditional classifier evaluation.")
    elif experiment == "Dataset and split":
        data, split = result_file("results/dataset/dataset_summary.json"), result_file("results/dataset/split_manifest.json")
        if data is not None:
            metrics([("Heartbeats", f"{data['heartbeat_count']:,}"), ("Patients", data['patient_count']),
                     ("Eligible / excluded recordings", f"{data['eligible_recording_count']} / {data['excluded_recording_count']}")])
            table(pd.DataFrame(list(data["class_counts"].items()), columns=["class", "count"]), "Dataset class distribution")
        if split is not None:
            metrics([("Train patients", len(split["train_patients"])), ("Test patients", len(split["test_patients"])),
                     ("Patient overlap", len(set(split["train_patients"]) & set(split["test_patients"]))),
                     ("Train / test beats", f"{split['train_rows']:,} / {split['test_rows']:,}")])
        table_data = result_file("results/dataset/coverage_by_class.csv")
        if table_data is not None: table(table_data, "Separate full-cohort detection and retention coverage")
        st.caption("N versus selected abnormal annotations. Paced/unknown/non-beat labels excluded; records 102/104 lack MLII. "
                   "201/202 share one patient. No NST derivatives are independent training samples.")
    else:
        result = result_file("results/ml/model_comparison.csv")
        if result is not None: table(result, "Saved model comparison and training-CV selection metrics")
        stored_image("results/ml/confusion_matrices.png", "Saved held-out confusion matrices")
        stored_image("results/ml/roc_precision_recall.png", "Saved held-out ROC and precision-recall curves")
        stored_image("results/ml/per_patient_performance.png", "Saved per-patient abnormal F1 comparison")
        for path, label in [("results/ml/per_patient_metrics.csv", "Per-patient classification metrics"),
                            ("results/ml/per_annotation_metrics.csv", "Per-annotation binary target recall")]:
            rows = result_file(path)
            if rows is not None: table(rows, label)
        st.caption("The selected model was chosen on training patient-grouped CV only. No test-based tuning. "
                   "Undefined single-class patient metrics remain missing. Importance is not causality or clinical significance.")


def limitations():
    st.subheader("Research boundaries")
    st.markdown("""
- This is an **offline research prototype**, not a diagnostic system, real-time monitor or future disease-risk predictor.
- Zero-phase filtering, future RR intervals and post-peak windows require future samples. RR variability is not validated NN-based clinical HRV.
- Classifier scores describe the selected-abnormal heartbeat class. They are not calibrated clinical probabilities or future cardiovascular risk.
- Patient separation prevents direct subject overlap; only nine held-out patients and correlated beats limit generalization. Severe patient/subtype failures remain.
- Matched-window classification excludes missed/unknown/paced events in the retrospective experiment. New-record inference cannot automatically enforce those exclusions.
- CSV metadata is user-declared. Different leads, units, sampling frequency, devices or processing settings can invalidate model use.
- DC-powered hardware can still receive environmental mains interference. The notch stays optional and changes classifier compatibility.
- No medical advice, treatment recommendations or diagnostic conclusions are provided.
""")
    st.subheader("Proposed future research — not implemented")
    table(pd.DataFrame({"module": ["Adaptive preprocessing", "Explainable AI", "Agentic AI orchestration",
                                   "Personalized cardiovascular risk prediction", "Reinforcement learning"],
                        "status": ["Proposed; not implemented"] * 5}), "Proposed future modules and status")


def main():
    st.set_page_config(page_title="CardioAI — ECG Intelligence Research Platform", page_icon=":material/ecg_heart:", layout="wide")
    st.title("CardioAI — ECG Intelligence Research Platform")
    st.warning("Research prototype · Offline heartbeat analysis only. Not a medical diagnostic tool, "
               "real-time monitor or future cardiovascular risk predictor.")
    with st.sidebar:
        st.header("CardioAI")
        st.caption("ECG research workspace")
        page = st.selectbox("Workspace", PAGES, key="page")
        st.divider()
        st.caption("Local processing. No cloud inference or external patient-data services.")
    if page == PAGES[0]: overview()
    elif page in PAGES[1:3]:
        st.subheader(page)
        analysis = input_controls()
        if analysis is not None:
            if page == PAGES[1]: signal_view(analysis)
            else: classification_view(analysis)
        else: st.info("Choose an input and select Analyze ECG to begin.")
    elif page == PAGES[3]: experiments()
    else: limitations()


if __name__ == "__main__":
    main()
