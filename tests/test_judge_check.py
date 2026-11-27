import pytest

from agentscope.data import load_eval_cases
from agentscope.judge_check import cohens_kappa, load_labels, summarise


def test_kappa_perfect_chance_and_opposite() -> None:
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohens_kappa([True, False, True, False], [True, True, False, False]) == 0.0
    assert cohens_kappa([True, False], [False, True]) == -1.0


def test_kappa_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        cohens_kappa([], [])


def test_summarise_counts_the_two_kinds_of_error() -> None:
    rows = [
        {"human": True, "judge": True},
        {"human": False, "judge": True},  # false accept
        {"human": True, "judge": False},  # false reject
        {"human": False, "judge": False},
    ]
    s = summarise(rows)
    assert (s["agreement"], s["false_accepts"], s["false_rejects"]) == (0.5, 1, 1)
    assert len(s["disagreements"]) == 2


def test_hand_labels_reference_real_cases_and_are_balanced() -> None:
    labels = load_labels()
    ids = {c["id"] for c in load_eval_cases()}
    assert len(labels) == 30
    assert all(lab["case_id"] in ids for lab in labels)
    assert sum(lab["grounded"] for lab in labels) == 15
