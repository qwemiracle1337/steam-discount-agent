import pytest

from src.services.rag_service import compute_retrieval_metrics


def test_metrics_perfect_hit_at_1():
    m = compute_retrieval_metrics(["elden_ring", "hades", "witcher_3"], ["elden_ring"])
    assert m["hit@1"] == 1.0
    assert m["hit@3"] == 1.0
    assert m["recall@3"] == 1.0
    assert m["mrr@5"] == 1.0
    assert m["ndcg@5"] == pytest.approx(1.0)


def test_metrics_hit_at_rank_3():
    m = compute_retrieval_metrics(["doc_a", "doc_b", "target_1", "doc_c"], ["target_1"])
    assert m["hit@1"] == 0.0
    assert m["hit@3"] == 1.0
    assert m["recall@3"] == 1.0
    assert m["mrr@5"] == pytest.approx(1.0 / 3.0)
    assert 0.4 < m["ndcg@5"] < 0.6


def test_metrics_partial_multi_relevant():
    m = compute_retrieval_metrics(
        ["rel_1", "noise_1", "noise_2", "rel_2", "noise_3"],
        ["rel_1", "rel_2"],
    )
    assert m["hit@1"] == 1.0
    assert m["hit@3"] == 1.0
    assert m["recall@3"] == pytest.approx(0.5)
    assert m["recall@5"] == pytest.approx(1.0)
    assert m["mrr@5"] == 1.0
    assert 0.8 < m["ndcg@5"] < 0.95


def test_metrics_complete_miss():
    m = compute_retrieval_metrics(["a", "b", "c", "d", "e"], ["x", "y"])
    assert m["hit@1"] == 0.0
    assert m["hit@3"] == 0.0
    assert m["recall@3"] == 0.0
    assert m["mrr@5"] == 0.0
    assert m["ndcg@5"] == 0.0
