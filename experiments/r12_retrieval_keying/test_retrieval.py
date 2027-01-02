"""Unit tests for R12 retrieval keying: partition consistency, zero overlap, causality, and W_mem gradients."""

import torch

from experiments.r12_retrieval_keying.paraphrase_data import (
    TEST_ENTITIES,
    TRAIN_ENTITIES,
    build_haystack_clauses,
    build_split,
    build_zero_overlap_paraphrase_pairs,
)
from experiments.r12_retrieval_keying.retrieval import (
    BM25Index,
    SalienceWMemAdapter,
    exact_lexical_binding_predict,
    gibbs_retrieve,
    infonce_align_loss,
)
from experiments.r11_ttt_vs_3tier import synthetic as syn


def test_disjoint_entities_and_zero_lexical_overlap():
    assert set(TRAIN_ENTITIES).isdisjoint(set(TEST_ENTITIES))
    tr_p, te_p = build_zero_overlap_paraphrase_pairs()
    assert len(tr_p) == 24 and len(te_p) == 24
    # BM25 must score 0 on zero-overlap target vs itself!
    for fact, query in te_p[:5]:
        idx = BM25Index([fact])
        assert idx.score_all(query)[0] == 0.0


def test_exact_lexical_binding_solves_r11_synthetic():
    for length in (256, 512, 2048):
        x, y = syn.generate("test", length, 0, n=32)
        pred = exact_lexical_binding_predict(x)
        assert (pred == y).all(), f"Lexical baseline should get 100% on synthetic length={length}"


def test_gibbs_retrieve_partition_consistency():
    torch.manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(4, 32), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(4, 16, 32), dim=-1)
    v = torch.randn(4, 16, 10)
    out, w = gibbs_retrieve(q, k, v, tau=0.06, recency_bias=0.25)
    assert out.shape == (4, 10)
    assert torch.allclose(w.sum(dim=-1), torch.ones(4), atol=1e-6)
    assert (w >= 0).all()


def test_salience_wmem_param_count_and_gradients():
    d = 64
    adapter = SalienceWMemAdapter(d_model=d, k_dim=32, seed=42)
    assert adapter.param_count() == 3 * d + 2
    # Check W_0 is orthonormal rows
    gram = adapter.w0 @ adapter.w0.T
    assert torch.allclose(gram, torch.eye(32), atol=1e-5)

    u_q = [torch.randn(6, d) for _ in range(4)]
    v_q = [torch.randn(6, d) for _ in range(4)]
    u_p = [torch.randn(8, d) for _ in range(4)]
    v_p = [torch.randn(8, d) for _ in range(4)]
    kq = adapter.encode_batch(u_q, v_q)
    kp = adapter.encode_batch(u_p, v_p)
    assert torch.allclose(kq.norm(dim=-1), torch.ones(4), atol=1e-5)
    loss = infonce_align_loss(kq, kp)
    loss.backward()
    for name, p in adapter.named_parameters():
        assert p.grad is not None and p.grad.abs().sum().item() > 0, f"No grad on {name}"


def test_haystack_builder_places_target_and_overwrites():
    clauses, idx = build_haystack_clauses(
        "TARGET", 0.8, 50, seed=1, extra_clauses=[(0.1, "OLD1"), (0.4, "OLD2")]
    )
    assert len(clauses) == 50
    assert clauses[idx] == "TARGET"
    assert "OLD1" in clauses[:idx] and "OLD2" in clauses[:idx]
    tr = build_split(TRAIN_ENTITIES, seed=1, n_pairs=32)
    te = build_split(TEST_ENTITIES, seed=2, n_pairs=32)
    assert {p.entity for p in tr}.isdisjoint({p.entity for p in te})
