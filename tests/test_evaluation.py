"""Answer parsing, scoring and the grounding check."""

from __future__ import annotations

import json

from orion_agent.evaluation import grounding, numbers_in, parse_answer, score_answer, score_run

NUM_Q = {"id": "q", "answer_type": "number", "reference": 0.4214, "unit": "fraction",
         "tolerance": {"abs": 0.001}}


def test_parse_answer_takes_last_tag_and_rejects_bad_json():
    t = 'x <answer>{"value": 1}</answer> y <answer>{"declined": false, "value": 2}</answer>'
    assert parse_answer(t) == {"declined": False, "value": 2}
    assert parse_answer("<answer>{value: 2}</answer>") is None
    assert parse_answer("no tag") is None


def test_score_number_with_percent_conversion():
    assert score_answer(NUM_Q, {"value": 0.4213}).outcome == "correct"
    s = score_answer(NUM_Q, {"value": 42.14})
    assert s.outcome == "correct" and "percent" in s.note
    assert score_answer(NUM_Q, {"value": 0.43}).outcome == "incorrect"
    assert score_answer(NUM_Q, {"value": "about 0.4214"}).outcome == "correct"
    assert score_answer(dict(NUM_Q, tolerance={"rel": 0.01}), {"value": 0.425}).correct


def test_score_choice_ranking_set_and_declines():
    q = {"id": "c", "answer_type": "choice", "reference": "CRC01", "aliases": ["slide CRC01"]}
    assert score_answer(q, {"value": "crc01"}).correct
    assert score_answer(q, {"value": "Slide CRC01"}).correct
    assert score_answer(q, {"declined": True}).outcome == "wrong_decline"
    r = {"id": "r", "answer_type": "ranking", "reference": ["CRC01", "CRC02"]}
    assert score_answer(r, {"value": ["CRC01", "CRC02"]}).correct
    assert not score_answer(r, {"value": ["CRC02", "CRC01"]}).correct
    s = {"id": "s", "answer_type": "set", "reference": ["CRC01", "CRC02"]}
    assert score_answer(s, {"value": ["crc02", "crc01"]}).correct
    u = {"id": "u", "answer_type": "number", "reference": None, "expect_decline": True}
    assert score_answer(u, {"declined": True}).outcome == "correct_decline"
    assert score_answer(u, {"value": 0.3}).outcome == "answered_unanswerable"
    assert score_answer(u, None).outcome == "no_answer"


def test_numbers_in_skips_identifiers():
    got = [s for s, _, _ in numbers_in("CRC01 CD8 T: 42.1% of 37,186 cells, log2 ratio −1.23")]
    assert got == ["42.1", "37,186", "−1.23"]


TOOLS = [{"name": "distance_to_epithelium", "input": {"slide": "CRC01", "within_um": 20},
          "is_error": False,
          "output": json.dumps({"n": 37186, "median_um": 26.9, "fraction_within": 0.4214,
                                "log2_ratio": -1.23})}]


def test_grounding_accepts_rounding_and_percent_but_flags_invented_numbers():
    text = ("Median 26.9 µm (about 27 µm); 42.1% (0.42) of 37,186 CD8 T cells lie within 20 µm. "
            "Depleted at 2^−1.2. <answer>{\"value\": 0.4214}</answer>")
    g = grounding(text, TOOLS, "What fraction of CD8 T cells in CRC01 are within 20 µm?")
    assert g["n_unsupported"] == 0, g
    g = grounding("Median 26 µm; roughly 45% are close; about 2x fewer.", TOOLS, "q")
    assert g["unsupported"] == ["26", "45"]          # truncation and invention; "2" is trivial


def test_grounding_ignores_error_outputs():
    bad = [dict(TOOLS[0], is_error=True)]
    assert grounding("26.9", bad, "q")["unsupported"] == ["26.9"]


def test_score_run_combines_outcome_and_grounding():
    log = {"question": "q?", "stop": "end_turn", "tool_calls": TOOLS,
           "final_text": 'It is 0.4214 (or 0.5). <answer>{"declined": false, "value": 0.4214}'
                         "</answer>", "usage": {"input_tokens": 10}}
    r = score_run(NUM_Q, log)
    assert r["outcome"] == "correct" and r["grounding_unsupported"] == ["0.5"]
    assert r["usage_input_tokens"] == 10
    assert score_run(NUM_Q, dict(log, stop="error"))["outcome"] == "no_answer"


def test_magnitude_suffixes_scale_value_and_precision():
    got = numbers_in("about 1.2M cells, 37k CD8 T cells, 4.8 million in all, 20 µm")
    assert got == [("1.2M", 1.2e6, -5), ("37k", 37e3, -3), ("4.8 million", 4.8e6, -5),
                   ("20", 20.0, 0)]
    tools = [{"name": "x", "is_error": False, "input": {},
              "output": json.dumps({"n_cells": 1238917, "n": 37186})}]
    assert grounding("about 1.2M cells and 37k CD8 T cells", tools, "q")["n_unsupported"] == 0
    assert grounding("about 1.5M cells", tools, "q")["unsupported"] == ["1.5M"]


def test_ordinals_are_not_claims():
    assert [x for x, _, _ in numbers_in("the 25th to 75th percentile, 1st and 2nd slides")] == []
    assert [x for x, _, _ in numbers_in("27.7 to 189.5 µm (25th-75th)")] == ["27.7", "189.5"]


def test_unsupported_numbers_split_into_derivable_and_unexplained():
    tools = [{"name": "x", "is_error": False, "input": {},
              "output": json.dumps({"a": {"n": 37186}, "b": {"n": 9894}, "c": {"n": 11391},
                                    "med_used": 77.9, "med_alt": 66.0})}]
    g = grounding("58,471 cells in all; the median is 15% shorter; and 12,345 others.", tools,
                  "q")
    assert g["derivable"] == ["58,471"] and g["unexplained"] == ["12,345"]
    assert g["unattributable"] == ["15"]     # two digits: too coarse to attribute


def test_numbers_in_json_keys_are_traced():
    tools = [{"name": "x", "is_error": False, "input": {},
              "output": json.dumps({"fraction_within_20um": 0.22})}]
    assert grounding("0.22 are within 20 µm", tools, "q")["n_unsupported"] == 0
