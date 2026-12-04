import math
import pytest
from domain.decision.ahp.expert_preferences import evaluate_preferences, matrix_from_pairs, suggested_pairs
from infrastructure.exporters.decision_report_exporter import _analysis_methods_summary


def test_consistent_matrix_and_two_criterion_boundary():
    result = evaluate_preferences(["a", "b", "c"], [2, 6, 3])
    assert result["weights"] == pytest.approx([0.6, 0.3, 0.1])
    assert result["CR"] == pytest.approx(0, abs=1e-12)
    assert result["consistent"]
    assert result["largest_deviations"] == []
    assert evaluate_preferences(["a", "b"], [1/9])["weights"] == pytest.approx([0.1, 0.9])
    assert suggested_pairs([0.6, 0.4]) == [2]  # nearest in logarithmic scale


def test_cyclic_preferences_warn_and_identify_deviations():
    result = evaluate_preferences(["a", "b", "c"], [9, 1/9, 9])
    assert not result["consistent"]
    assert result["CR"] > 0.1
    assert result["weights"] == pytest.approx([1/3]*3)
    assert len(result["largest_deviations"]) == 3
    assert all(p["log_deviation"] == pytest.approx(math.log(9)) for p in result["largest_deviations"])
    for i in range(3):
        for j in range(3):
            assert result["matrix"][i][j]*result["matrix"][j][i] == pytest.approx(1)


@pytest.mark.parametrize("bad", [[], [0], [1.5], [10], [float('nan')], [float('inf')], [True], ['3']])
def test_invalid_pairs(bad):
    with pytest.raises(ValueError):
        matrix_from_pairs(2, bad)


def test_expert_evidence_in_human_report():
    diagnostic = evaluate_preferences(["a", "b", "c"], [9, 1/9, 9])
    rows = _analysis_methods_summary({"ahp": {"by_scope": {"technical": {"criteria": {
        "weights_source": "expert_pairwise", "expert_matrix": diagnostic,
        "labels": ["a", "b", "c"], "weights": diagnostic["weights"]}}}}})
    assert any("выше порога" in row for row in rows)
    assert any("a = 0.3333" in row for row in rows)
