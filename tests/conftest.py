import pytest

import HyperRD as hrd


@pytest.fixture
def toy():
    """Small hypergraph with a 3-edge, a 2-edge, a singleton edge and an isolated node."""
    return hrd.Hypergraph([[1, 2, 3], [2, 4], [5]], nodes=[6])


@pytest.fixture
def rsc():
    p1, p2 = hrd.rsc_probabilities(300, k1=20, k2=6)
    return hrd.random_simplicial_complex(300, p1, p2, seed=7)
