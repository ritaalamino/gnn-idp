"""Testes de ponta a ponta: gerador -> grafo heterogêneo -> modelo -> perda -> catálogo."""
import torch
from qgnn_idp.data.synthetic import generate_process, GenConfig
from qgnn_idp.data.graph_builder import build_graph, PAIR_FEATURES
from qgnn_idp.prediction.model import QGNNIDP, ModelConfig, idp_loss
from qgnn_idp.evaluation.catalog import build_catalog


def _sample(**kw):
    sp = generate_process(GenConfig(seed=3, n_cases=200), name="T")
    return sp, build_graph(sp.log, sp.model_edges, sp.domain_edges, sp.labels, name="T", **kw)


def test_graph_structure_and_labels():
    sp, g = _sample()
    assert set(g.hetero.node_types) == {"activity", "resource", "object", "context"}
    assert g.pair_x.shape[1] == len(PAIR_FEATURES)
    # candidatos excluem arestas do modelo normativo; gabarito inteiro está entre os candidatos
    assert int(g.y_exist.sum()) == len(sp.labels)
    assert set(g.y_cat[g.y_exist == 1].tolist()) == {0, 1, 2, 3, 4}
    names = g.activities
    cand = {(names[i], names[j]) for i, j in g.cand.T.tolist()}
    assert not cand & set(sp.model_edges)


def test_planted_dependencies_have_expected_signatures():
    sp, g = _sample()
    k = {f: PAIR_FEATURES.index(f) for f in PAIR_FEATURES}
    for c, (thr_feat, lo) in {0: ("R_j_req_i", 0.8), 1: ("exclusividade", 0.6)}.items():
        m = g.y_cat == c
        assert (g.pair_x[m, k[thr_feat]] > lo).all()


def test_forward_loss_backward_and_mask():
    _, g = _sample(cat_mask=[1, 1, 0, 1, 1])
    for q in (False, True):
        model = QGNNIDP(ModelConfig(quantum=q))
        out = model(g)
        M = g.cand.size(1)
        assert out["logit_exist"].shape == (M,) and out["logit_cat"].shape == (M, 5)
        assert (torch.softmax(out["logit_cat"], 1)[:, 2] < 1e-6).all()      # C3 mascarada
        loss, _, _ = idp_loss(out, g)
        loss.backward()
        if q:
            assert model.quantum.theta.grad is not None and model.lam_raw.grad is not None


def test_lambda_one_reduces_to_core():
    _, g = _sample()
    torch.manual_seed(0)
    m = QGNNIDP(ModelConfig(quantum=True, lambda_mix=1.0, learn_lambda=False)).eval()
    out = m(g)
    assert torch.allclose(out["A"], out["alpha"], atol=1e-3)


def test_catalog():
    _, g = _sample()
    m = QGNNIDP(ModelConfig(quantum=True)).eval()
    with torch.no_grad():
        cat = build_catalog(g, m(g), threshold=0.0, only_positive=False)
    assert len(cat) == g.cand.size(1) and {"fonte", "alvo", "categoria", "Q_quantica"} <= set(cat.columns)


def test_iteration2_model_forward_and_homogeneous_ablation():
    _, g = _sample()
    v2 = dict(mediated=True, use_rgcn=False, eps_ple=8, pos_weight_pow=0.5)
    for extra in (dict(), dict(quantum=True), dict(heterogeneous=False), dict(use_pair_evidence=False)):
        model = QGNNIDP(ModelConfig(**v2, **extra))
        out = model(g)
        loss, _, _ = idp_loss(out, g, pw_pow=0.5)
        loss.backward()
        assert torch.isfinite(loss)


def test_inductive_miner_baseline_runs():
    from qgnn_idp.evaluation.inductive_miner import im_scores
    sp, g = _sample()
    s = im_scores(sp.log, g.activities, g.cand.numpy())
    assert s.shape[0] == g.cand.size(1) and set(s.tolist()) <= {0.0, 1.0}


def test_classical_control_has_same_capacity_as_quantum_extension():
    n = lambda **k: sum(p.numel() for p in QGNNIDP(ModelConfig(**k)).parameters())
    assert n(bilinear_ctrl=True) == n(quantum=True) == n() + 276
    _, g = _sample()
    out = QGNNIDP(ModelConfig(bilinear_ctrl=True))(g)
    assert out["Q"].min() >= 0 and out["Q"].max() <= 1
