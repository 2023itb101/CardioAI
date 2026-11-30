"""Explicit binary beat-label policy, not diagnosis or patient risk labels."""

from .rpeak_detection import BEAT_SYMBOLS

NORMAL_SYMBOLS = ("N",)
ABNORMAL_SYMBOLS = ("L", "R", "B", "A", "a", "J", "S", "V", "r", "F", "e", "j", "n", "E")
EXCLUDED_BEAT_SYMBOLS = ("/", "f", "Q", "?")
NON_BEAT_SYMBOLS = ("", "[", "!", "]", "x", "(", ")", "p", "t", "u", "`", "'", "^", "|", "~", "+", "s", "T", "*", "D", "=", '"', "@")


def map_annotation_symbol(symbol):
    """N -> 0; selected conduction/ectopic/escape/fusion beats -> 1; else None."""
    if not isinstance(symbol, str):
        raise ValueError("Annotation symbol must be a string.")
    if symbol in NORMAL_SYMBOLS:
        return 0
    if symbol in ABNORMAL_SYMBOLS:
        return 1
    return None


def exclusion_reason(symbol):
    """Keep excluded paced/unknown beats distinct from non-beat/unknown codes."""
    if map_annotation_symbol(symbol) is not None:
        return None
    if symbol in ("/", "f"):
        return "paced_beat"
    if symbol in ("Q", "?"):
        return "unknown_beat"
    return "non_beat" if symbol in NON_BEAT_SYMBOLS else "unrecognized_symbol"


def label_mapping_manifest():
    """JSON-ready complete included/excluded standard-symbol lists."""
    assert set(NORMAL_SYMBOLS + ABNORMAL_SYMBOLS + EXCLUDED_BEAT_SYMBOLS) == set(BEAT_SYMBOLS)
    return {
        "target_column": "class_label", "classes": {"0": "normal_N", "1": "selected_abnormal_beat"},
        "included_symbols": {"0": list(NORMAL_SYMBOLS), "1": list(ABNORMAL_SYMBOLS)},
        "excluded_beat_symbols": list(EXCLUDED_BEAT_SYMBOLS), "excluded_non_beat_symbols": list(NON_BEAT_SYMBOLS),
        "unrecognized_policy": "Exclude every symbol not explicitly included; never infer abnormal from an unknown code.",
        "matching_policy": "Match all standard beat annotations before excluding paced/unknown beats; exclude unmatched detections.",
        "scope": "Binary heartbeat-level research labels; N does not imply a healthy patient or normal rhythm.",
        "source": "https://physionet.org/static/lightwave/doc/annotations.html",
    }
