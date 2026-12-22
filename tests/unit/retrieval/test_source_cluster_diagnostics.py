import pytest

from experiments.retrieval.run_retrieval_evaluation import (
    source_cluster_diagnostics,
)


def test_source_cluster_diagnostics_macro_average_and_per_source_counts():
    rows = [
        {"scope_source": "source-a", "answerable": True, "gate_accepted": True},
        {"scope_source": "source-a", "answerable": True, "gate_accepted": False},
        {"scope_source": "source-a", "answerable": False, "gate_accepted": True},
        {"scope_source": "source-a", "answerable": False, "gate_accepted": False},
        {"scope_source": "source-b", "answerable": True, "gate_accepted": True},
        {"scope_source": "source-b", "answerable": True, "gate_accepted": True},
        {"scope_source": "source-b", "answerable": False, "gate_accepted": False},
        {"scope_source": "source-b", "answerable": False, "gate_accepted": False},
    ]

    result = source_cluster_diagnostics(rows, bootstrap_replicates=500)

    assert result["source_count"] == 2
    assert result["aggregation"] == "equal_weight_macro_average_per_source_document"
    assert result["false_acceptance_rate"] == pytest.approx(0.25)
    assert result["false_abstention_rate"] == pytest.approx(0.25)
    assert result["per_source"]["source-a"]["false_acceptances"] == 1
    assert result["per_source"]["source-a"]["false_abstentions"] == 1
    assert result["per_source"]["source-b"]["false_acceptance_rate"] == 0.0
    assert result["per_source"]["source-b"]["false_abstention_rate"] == 0.0


def test_source_cluster_bootstrap_is_deterministic_for_a_fixed_seed():
    rows = [
        {"scope_source": source, "answerable": answerable, "gate_accepted": accepted}
        for source, decisions in {
            "source-a": [(True, True), (True, False), (False, True), (False, False)],
            "source-b": [(True, True), (True, True), (False, False), (False, False)],
            "source-c": [(True, False), (True, False), (False, True), (False, True)],
        }.items()
        for answerable, accepted in decisions
    ]

    first = source_cluster_diagnostics(rows, bootstrap_replicates=1_000, random_seed=17)
    second = source_cluster_diagnostics(rows, bootstrap_replicates=1_000, random_seed=17)

    assert first["false_acceptance_cluster_bootstrap_95"] == second[
        "false_acceptance_cluster_bootstrap_95"
    ]
    assert first["false_abstention_cluster_bootstrap_95"] == second[
        "false_abstention_cluster_bootstrap_95"
    ]
    assert first["bootstrap_replicates"] == 1_000


def test_source_cluster_diagnostics_counts_top_hits_from_query_source():
    rows = [
        {
            "scope_source": "source-a",
            "answerable": True,
            "gate_accepted": True,
            "top_results": [{"source": "source-a"}],
        },
        {
            "scope_source": "source-a",
            "answerable": False,
            "gate_accepted": True,
            "top_results": [{"source": "source-a"}],
        },
        {
            "scope_source": "source-b",
            "answerable": True,
            "gate_accepted": True,
            "top_results": [{"source": "source-b"}],
        },
        {
            "scope_source": "source-b",
            "answerable": False,
            "gate_accepted": True,
            "top_results": [{"source": "other-source"}],
        },
    ]

    result = source_cluster_diagnostics(rows, bootstrap_replicates=100)

    assert result["false_acceptance_count"] == 2
    assert result["false_acceptance_top_source_match_count"] == 1
    assert result["false_acceptance_top_source_match_rate"] == 0.5


def test_source_cluster_diagnostics_rejects_missing_source_or_class():
    with pytest.raises(ValueError, match="scope_source"):
        source_cluster_diagnostics(
            [{"answerable": True, "gate_accepted": True}]
        )

    with pytest.raises(ValueError, match="both answerability classes"):
        source_cluster_diagnostics(
            [
                {
                    "scope_source": "source-a",
                    "answerable": True,
                    "gate_accepted": True,
                }
            ]
        )


@pytest.mark.parametrize("replicates", [0, -1])
def test_source_cluster_diagnostics_rejects_invalid_bootstrap_size(replicates):
    rows = [
        {"scope_source": "source-a", "answerable": True, "gate_accepted": True},
        {"scope_source": "source-a", "answerable": False, "gate_accepted": False},
    ]

    with pytest.raises(ValueError, match="bootstrap_replicates must be positive"):
        source_cluster_diagnostics(rows, bootstrap_replicates=replicates)