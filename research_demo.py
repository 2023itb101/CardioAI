"""Offline CardioAI research demonstration."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.research_orchestration import explain_logistic, run_record
from src.inference import load_selected_model


def main():
    st.title("CardioAI offline research demo")
    st.caption("Cached ECG → signal processing → heartbeat scores → explanations")
    st.warning("Research prototype for offline heartbeat classification.")
    records = sorted(path.stem for path in Path("data/mitdb/1.0.0").glob("*.hea")
                     if path.stem not in {"102", "104"})
    if not records:
        st.error("The original MIT-BIH cache is missing.")
        return
    record = st.selectbox("Cached MIT-BIH record", records, index=records.index("106") if "106" in records else 0)
    if st.button("Run offline analysis"):
        try:
            st.session_state.research_result = (record, *run_record(record))
        except (OSError, ValueError, RuntimeError) as error:
            st.session_state.pop("research_result", None)
            st.error(str(error))
    if "research_result" in st.session_state:
        used_record, analysis, predictions, cnn, trace = st.session_state.research_result
        st.subheader(f"Record {used_record}")
        st.write(trace)
        count = min(len(analysis["raw"]), 3600)
        st.line_chart(pd.DataFrame({"time_s": range(count), "Raw": analysis["raw"][:count],
                                    "Filtered": analysis["filtered"][:count]}).assign(
                    time_s=lambda frame: frame.time_s / analysis["sampling_frequency"]).set_index("time_s"),
                    x_label="Seconds", y_label="mV", alt="First ten seconds of raw and filtered ECG")
        if predictions is not None:
            st.dataframe(predictions.head(100), alt="Heartbeat model predictions")
            beat = st.selectbox("Explain heartbeat sample", predictions.rpeak_sample)
            index = int(predictions.index[predictions.rpeak_sample.eq(beat)][0])
            window = analysis["segments"].heartbeats[index]
            st.line_chart(pd.DataFrame({"mV": window}, index=(pd.Series(range(len(window))) - 72) / 360),
                          x_label="Seconds relative to R peak", y_label="mV", alt="Selected heartbeat waveform")
            if cnn is not None:
                from src.waveform_model import explain_waveform
                starts, deltas = explain_waveform(cnn[0], window, *cnn[1:])
                st.bar_chart(pd.DataFrame({"score_change": deltas}, index=(starts - 72) / 360),
                             x_label="Occluded region start, seconds relative to R peak",
                             y_label="Original minus masked score", alt="CNN waveform occlusion contributions")
            else:
                baseline, meta = load_selected_model()
                values, intercept = explain_logistic(baseline, analysis["features"].iloc[[index]])
                st.caption(f"Logistic model log-odds contributions. Intercept: {intercept:.3f}")
                st.bar_chart(pd.DataFrame({"contribution": values}, index=meta["feature_columns"]),
                             alt="Logistic model feature contributions")
    st.subheader("Saved research experiments")
    selection = Path("results/waveform/selection.json")
    if selection.is_file():
        saved = json.loads(selection.read_text())
        st.caption(f"Grouped validation selection: {saved['selected'].upper()} (mean abnormal F1).")
    for name, filename in (("Patient holdout classifier comparison", "holdout.json"),
                           ("Offline filter policy replay", "offline_rl.json")):
        path = Path("results/waveform") / filename
        st.markdown(f"**{name}**")
        if path.is_file():
            payload = json.loads(path.read_text())
            table = pd.DataFrame(payload).T if isinstance(payload, dict) else pd.DataFrame(payload)
            st.dataframe(table, alt=name)
        else:
            st.info("Results are available after running the corresponding experiment.")
    st.caption("The policy experiment uses two source records. It evaluates filtering error independently of classification.")
    st.caption("Matched holdout metrics apply to expert-matched eligible beats. Record analysis scores complete detected windows.")


if __name__ == "__main__":
    main()
