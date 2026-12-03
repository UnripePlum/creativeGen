import math

import torch

from shadowgen.metrics.agreement import auc, average_ranks, spearman, top_k_hits
from shadowgen.metrics.contrastive import subject_probs, true_rank


def _unit(v):
    v = torch.tensor(v, dtype=torch.float32)
    return v / v.norm(dim=-1, keepdim=True)


def test_subject_probs_is_softmax_of_scaled_cosine():
    text = _unit([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    img = _unit([[1, 1, 0]])
    p = subject_probs(img, text, logit_scale=100.0)
    c = 1 / math.sqrt(2)
    e = torch.tensor([math.exp(100 * c), math.exp(100 * c), 1.0])
    assert torch.allclose(p[0], e / e.sum(), atol=1e-6)
    assert torch.allclose(p.sum(-1), torch.ones(1))


def test_logit_scale_sharpens():
    text = _unit([[1, 0], [0, 1]])
    img = _unit([[2, 1]])
    assert subject_probs(img, text, 100.0)[0, 0] > subject_probs(img, text, 1.0)[0, 0] > 0.5


def test_true_rank():
    probs = torch.tensor([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.4, 0.2, 0.4]])
    ranks = true_rank(probs, torch.tensor([0, 2, 2]))
    assert ranks.tolist() == [1, 3, 2]  # tie at 0.4 counts against the true subject


def test_average_ranks_and_spearman():
    assert average_ranks([3.0, 1.0, 1.0, 2.0]) == [4.0, 1.5, 1.5, 3.0]
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert math.isnan(spearman([1, 2, 3], [5, 5, 5]))


def test_auc_and_top_k():
    assert auc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert auc([0.1, 0.2, 0.9, 0.8], [True, True, False, False]) == 0.0
    assert auc([0.5, 0.5], [True, False]) == 0.5
    assert math.isnan(auc([1.0, 2.0], [True, True]))
    assert top_k_hits([0.9, 0.1, 0.8, 0.7], [True, True, False, True], 2) == 1
