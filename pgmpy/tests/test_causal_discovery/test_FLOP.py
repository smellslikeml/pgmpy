"""
Tests for the sklearn-compatible FLOP class in pgmpy.causal_discovery.
"""

import numpy as np
import pandas as pd
import pytest

from pgmpy.base import DAG, PDAG
from pgmpy.causal_discovery import FLOP
from pgmpy.structure_score import get_scoring_method


def _linear_gaussian_data(n_samples, rng):
    # Strong-signal linear-Gaussian SCM. Parents: X1<-X0; X2<-X0,X1; X3<-X2.
    generator = np.random.default_rng(rng)
    x0 = generator.normal(0, 1, n_samples)
    x1 = 2.0 * x0 + generator.normal(0, 0.3, n_samples)
    x2 = 1.5 * x0 - 1.8 * x1 + generator.normal(0, 0.3, n_samples)
    x3 = 2.0 * x2 + generator.normal(0, 0.3, n_samples)
    return pd.DataFrame({"X0": x0, "X1": x1, "X2": x2, "X3": x3})


_TRUE_SKELETON = {frozenset(edge) for edge in [("X0", "X1"), ("X0", "X2"), ("X1", "X2"), ("X2", "X3")]}


def _skeleton(graph):
    return {frozenset((u, v)) for u, v in graph.edges()}


def test_flop_recovers_strong_signal_skeleton():
    data = _linear_gaussian_data(3000, rng=0)
    flop = FLOP(restarts=5, show_progress=False, rng=0).fit(data)
    assert _skeleton(flop.causal_graph_) == _TRUE_SKELETON


def test_flop_maximizes_bic_against_true_dag():
    # The learned DAG must score at least as high as the data-generating DAG under the same BIC;
    # otherwise the search is not reaching a good optimum.
    data = _linear_gaussian_data(5000, rng=1)
    flop = FLOP(restarts=8, return_type="dag", show_progress=False, rng=0).fit(data)

    local_score = get_scoring_method(None, data).local_score
    true_parents = {"X0": (), "X1": ("X0",), "X2": ("X0", "X1"), "X3": ("X2",)}
    true_score = sum(local_score(node, parents) for node, parents in true_parents.items())

    assert flop.score_ >= true_score - 1e-6


def test_flop_is_deterministic_with_fixed_rng():
    data = _linear_gaussian_data(2000, rng=2)
    first = FLOP(restarts=5, show_progress=False, rng=0).fit(data)
    second = FLOP(restarts=5, show_progress=False, rng=0).fit(data)
    assert _skeleton(first.causal_graph_) == _skeleton(second.causal_graph_)


def test_flop_return_types():
    data = _linear_gaussian_data(1500, rng=3)
    assert isinstance(FLOP(restarts=3, return_type="dag", show_progress=False, rng=0).fit(data).causal_graph_, DAG)
    assert isinstance(FLOP(restarts=3, return_type="pdag", show_progress=False, rng=0).fit(data).causal_graph_, PDAG)


def test_flop_rejects_invalid_return_type():
    data = _linear_gaussian_data(500, rng=4)
    with pytest.raises(ValueError, match="return_type"):
        FLOP(return_type="cpdag", show_progress=False).fit(data)
