import numpy as np
import torch
import torch.nn as nn

from train import LogitAdjustedLoss, make_criterion


def test_logit_adjusted_tau_zero_is_plain_cross_entropy():
    # tau=0 zeroes the margin, so the loss must reduce exactly to cross-entropy.
    loss = LogitAdjustedLoss(np.array([100, 50, 10, 1]), tau=0.0)
    logits = torch.randn(8, 4)
    target = torch.randint(0, 4, (8,))
    assert torch.allclose(loss(logits, target),
                          nn.functional.cross_entropy(logits, target), atol=1e-6)


def test_logit_adjusted_buffer_is_tau_log_prior():
    counts = np.array([100, 50, 10, 1])
    tau = 1.5
    adj = LogitAdjustedLoss(counts, tau=tau).adjustment.numpy()
    expected = tau * np.log(counts / counts.sum())
    assert np.allclose(adj, expected, atol=1e-4)


def test_logit_adjusted_shifts_rarest_class_most():
    # The per-class margin must be monotone in frequency (rarest = most-negative shift).
    adj = LogitAdjustedLoss(np.array([1000, 100, 10]), tau=1.0).adjustment.numpy()
    assert adj[0] > adj[1] > adj[2]
    assert int(adj.argmin()) == 2


def test_make_criterion_routes_by_regime():
    counts = np.array([100, 50, 10, 1])
    dev = torch.device("cpu")
    balanced = make_criterion("finetune_balanced", counts, beta=0.9999, device=dev)
    assert isinstance(balanced, nn.CrossEntropyLoss) and balanced.weight is not None
    adjusted = make_criterion("finetune_logit_adjusted", counts, beta=0.9999, device=dev)
    assert isinstance(adjusted, LogitAdjustedLoss)
    plain = make_criterion("finetune", counts, beta=0.9999, device=dev)
    assert isinstance(plain, nn.CrossEntropyLoss) and plain.weight is None
