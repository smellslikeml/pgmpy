import math
from collections.abc import Callable, Hashable, Sequence

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from pgmpy import config
from pgmpy.base import DAG
from pgmpy.causal_discovery._base import BaseCausalDiscovery
from pgmpy.structure_score import BaseStructureScore, get_scoring_method

_EPS = 1e-10


class FLOP(BaseCausalDiscovery):
    """FLOP (Fast Learning of Order and Parents) score-based causal structure learning.

    FLOP searches over *variable orderings*. For a fixed ordering, the best-scoring DAG is obtained by
    selecting, for each variable, the subset of its predecessors that maximizes a decomposable score
    (grow-shrink parent selection). The ordering itself is optimized by *reinsertion* moves -- repeatedly
    taking a variable out of the order and placing it at the position that most improves the total score --
    wrapped in an iterated local search with a few random perturbations and restarts. This "embraces
    discrete search" instead of the continuous DAG relaxations of methods like NOTEARS, and on the
    linear-Gaussian BIC objective it reaches higher-scoring DAGs than exhaustive permutation search (``SP``)
    at a fraction of the cost.

    This is a pure-Python reimplementation of the algorithm of "Embracing Discrete Search: A Reasonable
    Approach to Causal Structure Learning" (Wienobst, Henckel, Weichwald, ICLR 2026,
    https://arxiv.org/abs/2510.04970). The reference Rust implementation accelerates the search with
    rank-one Cholesky score updates; here the (decomposable) score is evaluated through pgmpy's existing
    structure scores and memoized, which keeps the implementation simple and consistent with pgmpy's own
    scoring while remaining statistically faithful to the algorithm.

    Parameters
    ----------
    scoring_method : str or BaseStructureScore instance, default=None
        The decomposable score to maximize. If None, a score is chosen based on the data type; for
        continuous data this is the linear-Gaussian BIC the algorithm is designed for.

    restarts : int, default=10
        Number of iterated-local-search restarts. Each restart perturbs the best ordering found so far with
        ``round(log(n_variables))`` random reinsertions before re-optimizing. More restarts trade runtime
        for a better chance of reaching the global optimum.

    max_sweeps : int or None, default=None
        Maximum number of reinsertion sweeps per local search. If None, each local search runs until no
        reinsertion improves the score.

    return_type : str, default='pdag'
        The type of graph to return, 'dag' or 'pdag' (the CPDAG of the learned DAG's equivalence class).

    show_progress : bool, default=True
        If True, shows a progress bar over the restarts.

    rng : int, numpy.random.Generator or None, default=None
        Source of randomness for the ordering initialization and perturbations.

    Attributes
    ----------
    causal_graph_ : DAG or PDAG
        The learned causal graph.

    adjacency_matrix_ : pd.DataFrame
        Adjacency matrix representation of the learned causal graph.

    order_ : list
        The variable ordering that produced the learned graph.

    score_ : float
        The total decomposable score of the learned DAG.

    scoring_method_ : BaseStructureScore
        The structure score used for learning, resolved from ``scoring_method``.

    Examples
    --------
    >>> from pgmpy.models import LinearGaussianBayesianNetwork
    >>> from pgmpy.causal_discovery import FLOP
    >>> model = LinearGaussianBayesianNetwork.get_random(n_nodes=6, rng=0)  # doctest: +SKIP
    >>> data = model.simulate(n_samples=5000, rng=0)  # doctest: +SKIP
    >>> flop = FLOP(rng=0).fit(data)  # doctest: +SKIP

    References
    ----------
    .. footbibliography::
    """

    _tags = {
        "name": "flop",
        "data_types": ["continuous"],
        "identifiable_graph": "cpdag",
        "requires_target": False,
        "capability:multivariate": True,
        "capability:expert_knowledge": [],
        "assumption:causal_sufficiency": True,
        "assumption:acyclicity": True,
        "assumption:faithfulness": False,
        "assumption:linearity": True,
        "assumption:additive_noise": True,
        "assumption:gaussian_noise": True,
        "assumption:non_gaussian_noise": False,
        "assumption:low_noise": False,
    }

    def __init__(
        self,
        scoring_method: "str | BaseStructureScore | None" = None,
        restarts: int = 10,
        max_sweeps: int | None = None,
        return_type: str = "pdag",
        show_progress: bool = True,
        *,
        rng: "int | np.random.Generator | None" = None,
    ):
        self.scoring_method = scoring_method
        self.restarts = restarts
        self.max_sweeps = max_sweeps
        self.return_type = return_type
        self.show_progress = show_progress
        self.rng = rng

    def _fit(self, X: pd.DataFrame):
        if self.return_type.lower() not in ("dag", "pdag"):
            raise ValueError(f"return_type must be one of: dag, pdag. Got: {self.return_type}")
        if self.restarts < 0:
            raise ValueError(f"restarts must be non-negative, got {self.restarts}.")

        self.scoring_method_ = get_scoring_method(self.scoring_method, X)
        local_score = self.scoring_method_.local_score

        nodes = list(self.feature_names_in_)
        cache: dict[tuple[Hashable, tuple[Hashable, ...]], float] = {}

        def score(node: Hashable, parents: Sequence[Hashable]) -> float:
            key = (node, tuple(sorted(parents, key=str)))
            if key not in cache:
                cache[key] = local_score(node, key[1])
            return cache[key]

        rng = np.random.default_rng(self.rng)

        # Initialize the order by ascending marginal variance -- a cheap heuristic that tends to place
        # source-like variables first; the local search refines it regardless of the starting point.
        variances = X[nodes].var().to_dict()
        order = sorted(nodes, key=lambda node: variances[node])

        order, total, parents = self._local_search(order, score)
        best_order, best_total, best_parents = order, total, parents

        num_perturbations = max(1, round(math.log(max(len(nodes), 2))))
        for _ in tqdm(
            range(self.restarts),
            desc="FLOP restarts",
            disable=not (self.show_progress and config.SHOW_PROGRESS),
        ):
            perturbed = self._perturb(best_order, num_perturbations, rng)
            order, total, parents = self._local_search(perturbed, score)
            if total > best_total + _EPS:
                best_order, best_total, best_parents = order, total, parents

        self.order_ = best_order
        self.score_ = best_total

        current_model = DAG()
        current_model.add_nodes_from(best_order)
        for node, node_parents in best_parents.items():
            for parent in node_parents:
                current_model.add_edge(parent, node)

        if self.return_type.lower() == "dag":
            self.causal_graph_ = current_model
        else:
            self.causal_graph_ = current_model.to_pdag()

        self.adjacency_matrix_ = self.causal_graph_.to_adjacency(
            encoding="binary", nodelist=list(self.causal_graph_.nodes())
        )
        return self

    @staticmethod
    def _fit_parents(node: Hashable, predecessors: Sequence[Hashable], score: Callable) -> set:
        """Grow-shrink selection of the best-scoring parent set among ``predecessors``."""
        parents: set = set()
        # Grow: add the predecessor with the largest score gain until none improves.
        improved = True
        while improved:
            improved = False
            base = score(node, parents)
            best_gain, best_candidate = _EPS, None
            for candidate in predecessors:
                if candidate in parents:
                    continue
                gain = score(node, parents | {candidate}) - base
                if gain > best_gain:
                    best_gain, best_candidate = gain, candidate
            if best_candidate is not None:
                parents.add(best_candidate)
                improved = True
        # Shrink: drop any parent whose removal improves the score.
        improved = True
        while improved:
            improved = False
            base = score(node, parents)
            best_gain, best_candidate = _EPS, None
            for candidate in list(parents):
                gain = score(node, parents - {candidate}) - base
                if gain > best_gain:
                    best_gain, best_candidate = gain, candidate
            if best_candidate is not None:
                parents.discard(best_candidate)
                improved = True
        return parents

    def _score_order(self, order: Sequence[Hashable], score: Callable) -> tuple[float, dict]:
        total = 0.0
        parents = {}
        for index, node in enumerate(order):
            node_parents = self._fit_parents(node, order[:index], score)
            parents[node] = node_parents
            total += score(node, node_parents)
        return total, parents

    def _local_search(self, order: Sequence[Hashable], score: Callable) -> tuple[list, float, dict]:
        order = list(order)
        best_total, best_parents = self._score_order(order, score)

        sweeps = 0
        improved = True
        while improved:
            if self.max_sweeps is not None and sweeps >= self.max_sweeps:
                break
            sweeps += 1
            improved = False
            for node in list(order):
                rest = [other for other in order if other != node]
                current_position = order.index(node)
                for position in range(len(order)):
                    if position == current_position:
                        continue
                    candidate = rest[:position] + [node] + rest[position:]
                    total, parents = self._score_order(candidate, score)
                    if total > best_total + _EPS:
                        order, best_total, best_parents = candidate, total, parents
                        improved = True
                        break
                if improved:
                    break

        return order, best_total, best_parents

    @staticmethod
    def _perturb(order: Sequence[Hashable], num_moves: int, rng: np.random.Generator) -> list:
        order = list(order)
        for _ in range(num_moves):
            node_index = rng.integers(len(order))
            node = order.pop(node_index)
            order.insert(int(rng.integers(len(order) + 1)), node)
        return order
