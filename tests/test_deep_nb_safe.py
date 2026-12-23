"""N-HiTS on the 2026 test year stopped on Hyperion with "Expected parameter probs ... to satisfy the
constraint HalfOpenInterval(lower_bound=0.0, upper_bound=1.0)". neuralforecast's NB probs = x/(1+x) + 1e-8 rounds to
exactly 1.0 in float32 for large x; the loss now keeps probs below 1, and a diverging fold is retried once."""
from __future__ import annotations

import pandas as pd
import pytest

from heatmort.models import deep


def test_retry_once_on_divergence_only():
    calls = []

    def fit(cfg, name, fold, seed_offset=0):
        calls.append(seed_offset)
        if seed_offset == 0:
            raise ValueError("Expected parameter probs (Tensor of shape (1024, 15, 1)) of distribution ...")
        return pd.DataFrame({"mu": [1.0]})

    out = deep.fit_with_retry(None, "nhits", {"fold": 5}, fit=fit)
    assert calls == [0, 1] and len(out) == 1

    def other(cfg, name, fold, seed_offset=0):
        raise ValueError("something else")

    with pytest.raises(ValueError, match="something else"):
        deep.fit_with_retry(None, "nhits", {"fold": 5}, fit=other)

    def always(cfg, name, fold, seed_offset=0):
        raise ValueError("Expected parameter probs ...")

    with pytest.raises(ValueError):                      # a second divergence is not hidden
        deep.fit_with_retry(None, "nhits", {"fold": 5}, fit=always)


def test_nb_probs_kept_below_one():
    torch = pytest.importorskip("torch")
    pytest.importorskip("neuralforecast")
    from neuralforecast.losses.pytorch import nbinomial_scale_decouple
    from torch.distributions import NegativeBinomial

    out = (torch.tensor([[1.5], [1e8]]), torch.tensor([[-1.0], [1.0]]))   # row 2: mu*alpha ~ 1.3e8
    loc, scale = torch.zeros(2, 1), torch.ones(2, 1)
    tc0, p0 = nbinomial_scale_decouple(out, loc=loc, scale=scale)
    assert float(p0[1]) == 1.0                                          # the float32 rounding
    with pytest.raises(ValueError, match="probs"):
        NegativeBinomial(total_count=tc0, probs=p0, validate_args=True)
    tc1, p1 = deep.safe_nb_scale_decouple(out, loc=loc, scale=scale)
    NegativeBinomial(total_count=tc1, probs=p1, validate_args=True)     # accepted
    assert torch.equal(p1[0], p0[0]) and torch.equal(tc1, tc0)          # unchanged where valid
    assert float(p1[1]) < 1.0
    assert deep.nb_loss().scale_decouple is deep.safe_nb_scale_decouple
