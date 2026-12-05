"""Decode CDC NHEFS fixed-width public files and audit a historical HF outcome."""
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
import re
from urllib.request import urlopen

from .longitudinal_cohort import sha256

WAVES = {"n82hcfs.txt": "hcfs82", "n86hcfs.txt": "hcfs86",
         "n87hcfs.txt": "hcfs87", "n92hcfs.txt": "hcfs92", "n92hcfsp.txt": "hcfssup"}
BASE = "https://wwwn.cdc.gov/nchs/data/"
SOURCES = {
    **{name: BASE + "nhefs/" + name for name in (
        "n92vitl.txt", "vitl.inputs.labels.txt", *WAVES,
        *(name + ".inputs.labels.txt" for name in WAVES.values()))},
    **{name: BASE + "nhanes1/" + name for name in (
        "DU4233.txt", "DU4233.sas", "DU4091.txt", "DU4091.sas")},
}
PREDICTORS = ("age_years", "female", "sbp", "dbp", "heart_rate", "current_smoker")
HORIZONS = (365, 1825)
DIAGNOSES = ("PRINDIAG", "SECDDIAG", "THRDDIAG", "FRTHDIAG", "FFTHDIAG",
             "SXTHDIAG", "SVTHDIAG", "EGTHDIAG", "NNTHDIAG", "TNTHDIAG")


def fetch_sources(root, sources=SOURCES):
    """Cache verified public URLs. Leave a cached file intact unless moved by the user."""
    root.mkdir(parents=True, exist_ok=True)
    for name, url in sources.items():
        path = root / name
        if path.is_file():
            continue
        with urlopen(url, timeout=60) as response:
            contents = response.read(40_000_001)
        if not contents or len(contents) > 40_000_000 or contents.lstrip().lower().startswith((b"<html", b"<!doctype")):
            raise ValueError(f"Unusable CDC response: {name}")
        temp = path.with_suffix(path.suffix + ".part")
        temp.write_bytes(contents)
        temp.replace(path)


def layout(path):
    """Read documented one-based positions from CDC SAS input syntax."""
    text = path.read_text(encoding="latin-1")
    if path.suffix == ".sas":
        section = re.split(r"^\s*INPUT\b", text, maxsplit=1, flags=re.M | re.I)[1].split(";", 1)[0]
        fields = {}
        for name, first, last in re.findall(r"\b(\w+)\s+\$?\s*(\d+)(?:\s*-\s*(\d+))?", section):
            fields[name] = slice(int(first) - 1, int(last or first))
        return fields
    return {name: slice(int(start) - 1, int(start) - 1 + int(width))
            for start, name, width in re.findall(r"@(\d+)\s+(\w+)\s+\$CHAR(\d+)\.", text, re.I)}


def records(root, file, spec, names):
    columns = layout(root / spec)
    if not set(names) <= columns.keys():
        raise ValueError(f"Missing documented fields in {spec}: {set(names) - columns.keys()}")
    width = max(columns[key].stop for key in names)
    with (root / file).open(encoding="latin-1", newline="") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if len(line) < width:
                raise ValueError(f"Short record in {file}")
            yield {key: line[columns[key]].strip() for key in names}


def index_records(rows, key):
    indexed = {}
    for row in rows:
        identity = row[key]
        if not identity.isascii() or not identity.isdigit() or identity in indexed:
            raise ValueError("Expected unique numeric NHANES I sequence IDs")
        indexed[identity] = row
    return indexed


def documented_date(month, day, year):
    try:
        return date(int(year) + 1900, int(month), int(day)) if len(year) == 2 else None
    except ValueError:
        return None


def date_fields(row, names):
    return documented_date(*(row[key] for key in names))


def hospital_events(root, counts):
    dated, undated = defaultdict(set), defaultdict(set)
    for filename, spec in WAVES.items():
        columns = ("SEQNUM", "FACRCTYP", "MOADMIS", "DYADMIS", "YRADMIS", *DIAGNOSES)
        for row in records(root, filename, spec + ".inputs.labels.txt", columns):
            kind = row["FACRCTYP"]
            counts["facility_rows"] += 1
            if kind == "":
                counts["no_abstract_rows"] += 1
            if kind != "1":
                continue
            counts["abstracted_hospital_rows"] += 1
            if not any(re.fullmatch(r"428(?:[. ]?\d{1,2})?", row[key]) for key in DIAGNOSES):
                continue
            counts["hf_coded_rows"] += 1
            patient = row["SEQNUM"]
            recorded = date_fields(row, ("MOADMIS", "DYADMIS", "YRADMIS"))
            if recorded is None:
                raw_year = row["YRADMIS"]
                undated[patient].add(1900 + int(raw_year) if re.fullmatch(r"[789][0-9]", raw_year) else None)
                counts["hf_coded_undated_rows"] += 1
            else:
                dated[patient].add(recorded)
    counts["unique_patient_admission_days"] = sum(map(len, dated.values()))
    return dated, undated


def end_state(row, horizon):
    """Translate an audited timeline to model outcomes, including ambiguous dates."""
    index, death, end = row["index"], row["death"], row["interview"]
    event = row["first_event"]
    limit = index.toordinal() + horizon
    active_end = min(end.toordinal(), limit, death.toordinal() if death else limit)
    if any(year is None or year <= date.fromordinal(active_end).year for year in row["undated_years"]):
        return "indeterminate_event", None
    if event and event.toordinal() <= active_end:
        if event == death:
            return "indeterminate_event_death_order", None
        return "event", (event - index).days
    if death and death.toordinal() <= min(end.toordinal(), limit):
        return "competing_death", (death - index).days
    if end.toordinal() < limit:
        return "right_censored", (end - index).days
    return "event_free", horizon


def measured(value, minimum, maximum):
    """Map missing, sentinel, and out-of-range values to None."""
    if value.isdigit() and minimum <= int(value) <= maximum:
        return int(value)
    return None


def completed_interview_end(row, first, age, *, first_wave_only=False):
    """Extend reported follow-up only along complete, dated, applicable interviews."""
    if first_wave_only:
        return first
    latest = first
    for wave in (("86", "87", "92") if age >= 55 else ("87", "92")):
        if row[f"INTDIS{wave}"] != "01":
            break
        interview = date_fields(row, tuple(f"INTV{wave}{suffix}" for suffix in ("MO", "DY", "YR")))
        if interview is None or interview <= latest:
            break
        latest = interview
    return latest


def build_timelines(root, *, first_wave_only=False):
    fields = ("SEQNUM", "NEXAMMO", "NEXAMDY", "NEXAMYR", "NEXAMAGE", "SEXSUBJ",
              "CVITALST", "DTDTHMO", "DTDTHDY", "DTDTHYR",
              "INTDIS82", "INTV82MO", "INTV82DY", "INTV82YR",
              *(f"INTDIS{wave}" for wave in ("86", "87", "92")),
              *(f"INTV{wave}{suffix}" for wave in ("86", "87", "92") for suffix in ("MO", "DY", "YR")))
    all_people = index_records(records(root, "n92vitl.txt", "vitl.inputs.labels.txt", fields), "SEQNUM")
    if len(all_people) != 14407:
        raise ValueError("Vital/tracing file does not match the documented cohort size")
    exam = index_records(records(root, "DU4233.txt", "DU4233.sas",
                                 ("SEQN", "N1ME0718", "N1ME0721", "N1ME0225")), "SEQN")
    history = index_records(records(root, "DU4091.txt", "DU4091.sas",
                                    ("SEQN", "N1GM0477", "N1GM0379")), "SEQN")
    totals, excluded = Counter(), Counter()
    events, undated = hospital_events(root, totals)
    if (events.keys() | undated.keys()) - all_people.keys():
        raise ValueError("HF-coded hospitalizations contain unlinked sequence IDs")
    result = []
    for patient_id, row in all_people.items():
        index = date_fields(row, ("NEXAMMO", "NEXAMDY", "NEXAMYR"))
        contact = date_fields(row, ("INTV82MO", "INTV82DY", "INTV82YR"))
        death = date_fields(row, ("DTDTHMO", "DTDTHDY", "DTDTHYR"))
        predictors = exam.get(patient_id)
        prior = history.get(patient_id, {})
        age = measured(row["NEXAMAGE"], 25, 74)
        dates = events[patient_id]
        if index is None or not 1971 <= index.year <= 1975 or age is None:
            excluded["invalid_baseline"] += 1
        elif prior.get("N1GM0477") != "2":
            excluded["reported_prior_hf" if prior.get("N1GM0477") == "1" else "unknown_hf_history"] += 1
        elif predictors is None:
            excluded["unlinked_baseline_exam"] += 1
        elif any(d <= index for d in dates):
            excluded["prior_or_baseline_hf_admission"] += 1
        elif row["INTDIS82"] != "01" or not contact or contact <= index:
            excluded["no_dated_complete_first_wave_interview"] += 1
        elif ((row["CVITALST"] == "3" and death is None)
              or (death and (death <= index or any(d > death for d in dates)))):
            excluded["unresolved_death_chronology"] += 1
        else:
            result.append({
                "patient_id": patient_id, "index": index, "death": death,
                "interview": completed_interview_end(row, contact, age, first_wave_only=first_wave_only),
                "first_event": min(dates, default=None), "undated_years": undated[patient_id],
                "age_years": age, "female": {"1": 0, "2": 1}.get(row["SEXSUBJ"]),
                "sbp": measured(predictors["N1ME0718"], 30, 300),
                "dbp": measured(predictors["N1ME0721"], 10, 200),
                "heart_rate": measured(predictors["N1ME0225"], 20, 250),
                "current_smoker": {"1": 1, "2": 0}.get(prior.get("N1GM0379")),
            })
    if len(result) + sum(excluded.values()) != len(all_people):
        raise RuntimeError("Cohort reconciliation failed")
    return result, {"source_patients": len(all_people), "linked_exam": len(all_people.keys() & exam.keys()),
                    "linked_history": len(all_people.keys() & history.keys()), "baseline_eligible": len(result),
                    "exclusions": dict(excluded), "hospital_inventory": dict(totals),
                    "source_sha256": {file: sha256(root / file) for file in SOURCES}}
