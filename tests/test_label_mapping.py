"""Explicit positive/negative labels and safe handling of excluded symbols."""

import pytest

from src.label_mapping import (ABNORMAL_SYMBOLS, EXCLUDED_BEAT_SYMBOLS, NON_BEAT_SYMBOLS,
                               exclusion_reason, label_mapping_manifest, map_annotation_symbol)
from src.rpeak_detection import BEAT_SYMBOLS


def test_normal_is_exactly_N():
    assert map_annotation_symbol("N") == 0
    assert map_annotation_symbol("n") == 1


@pytest.mark.parametrize("symbol", ABNORMAL_SYMBOLS)
def test_included_abnormal_symbols(symbol):
    assert map_annotation_symbol(symbol) == 1
    assert exclusion_reason(symbol) is None


@pytest.mark.parametrize("symbol", EXCLUDED_BEAT_SYMBOLS + NON_BEAT_SYMBOLS + ("z", "not_a_label"))
def test_excluded_and_unknown_symbols(symbol):
    assert map_annotation_symbol(symbol) is None
    assert exclusion_reason(symbol) is not None


def test_complete_documented_beat_partition():
    manifest = label_mapping_manifest()
    included = set(manifest["included_symbols"]["0"] + manifest["included_symbols"]["1"])
    excluded = set(manifest["excluded_beat_symbols"])
    assert included.isdisjoint(excluded)
    assert included | excluded == set(BEAT_SYMBOLS)
    assert excluded == {"/", "f", "Q", "?"}
    assert exclusion_reason("/") == "paced_beat"
    assert exclusion_reason("?") == "unknown_beat"
    assert exclusion_reason("+") == "non_beat"
    assert exclusion_reason("z") == "unrecognized_symbol"
    with pytest.raises(ValueError):
        map_annotation_symbol(None)
