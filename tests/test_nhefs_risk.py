"""Meaningful checks for CDC field parsing and extended risk horizons."""
from datetime import date

import numpy as np
import pytest

from src.longitudinal_risk import aalen_johansen, censoring_weights, integrate_rates, outcomes
from src.nhefs_cohort import completed_interview_end, documented_date, end_state, layout
from train_nhefs_risk import meets_support, split_timelines


def test_cdc_layout_decodes_both_dialects(tmp_path):
    specs = [("baseline.sas", "INPUT\n SEQN 1-5\n SNP $ 6-7\n ;", "SEQN"),
             ("hospital.txt", "INPUT @1 SEQNUM $CHAR5.\n @6 SNP $CHAR2.", "SEQNUM")]
    for name, definition, sequence in specs:
        spec = tmp_path / name
        spec.write_text(definition)
        assert "0912329"[layout(spec)[sequence]] == "09123"
        assert "0912329"[layout(spec)["SNP"]] == "29"
    assert documented_date("02", "29", "72") == date(1972, 2, 29)
    assert documented_date("02", "29", "73") is None


def test_outcomes_use_admission_then_death_then_followup():
    row = dict(index=date(1971, 1, 1), first_event=date(1971, 8, 1),
               death=date(1971, 9, 1), interview=date(1982, 1, 1), undated_years=set())
    assert end_state(row, 365)[0] == "event"
    assert end_state({**row, "death": row["first_event"]}, 365)[0] == "indeterminate_event_death_order"
    assert end_state({**row, "undated_years": {1971}}, 365)[0] == "indeterminate_event"
    assert end_state({**row, "undated_years": {1980}}, 365)[0] == "event"
    assert end_state({**row, "first_event": None}, 365)[0] == "competing_death"
    assert end_state({**row, "interview": date(1971, 3, 1)}, 365)[0] == "right_censored"


def test_extended_horizon_changes_followup_and_expected_incidence():
    days, states = outcomes([{"status": "event", "observed_days": 1000},
                             {"status": "event_free", "observed_days": 3650}], 3650)
    assert aalen_johansen(days, states, 3650) == .5
    assert censoring_weights(days, states, 3650)[1] == 1
    cuts = (0, 1825, 3650)
    prediction = integrate_rates(np.array([[.2, .2]]), np.array([[.1, .1]]), cuts)
    assert prediction[0] == pytest.approx((.2 / .3) * (1 - np.exp(-.3)))


def test_temporal_split_does_not_use_outcome_fields():
    development, evaluation = split_timelines([
        {"patient_id": "1", "index": date(1973, 12, 31), "outcome": 0},
        {"patient_id": "2", "index": date(1974, 1, 1), "outcome": 1},
    ])
    assert [row["patient_id"] for row in development] == ["1"]
    assert [row["patient_id"] for row in evaluation] == ["2"]
    assert not meets_support({"event": 28, "competing_death": 131, "event_free": 2412}, "train")



def test_followup_requires_each_applicable_complete_wave():
    first = date(1983, 1, 1)
    subsequent = {"INTDIS86": "02", "INTDIS87": "01", "INTDIS92": "01"}
    for wave in ("86", "87", "92"):
        subsequent.update({f"INTV{wave}MO": "06", f"INTV{wave}DY": "01", f"INTV{wave}YR": wave})
    assert completed_interview_end(subsequent, first, age=60) == first
    assert completed_interview_end(subsequent, first, age=54) == date(1992, 6, 1)
    subsequent["INTDIS86"] = "01"
    subsequent["INTDIS87"] = "03"
    assert completed_interview_end(subsequent, first, age=60) == date(1986, 6, 1)
    assert completed_interview_end(subsequent, first, age=60, first_wave_only=True) == first
