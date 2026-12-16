import numpy as np
import openmdao.api as om
import pytest
from openmdao.utils.assert_utils import assert_check_partials
from py_wake.examples.data.hornsrev1 import wt_x, wt_y
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from topfarm.tests import npt
from topfarm.cost_models.electrical.simple_msp import ElNetLength
from topfarm.cost_models.utils.spanning_tree import mst, mst_edges


def test_mst_reference_lengths():
    x9, y9 = np.array([[50, 90],
                       [100, 150],
                       [200, 150],
                       [300, 140],
                       [340, 110],
                       [300, 55],
                       [200, 50],
                       [100, 50],
                       [160, 110]]).T

    for x, y, ref in [(x9, y9, 561.0566071630595), (wt_x, wt_y, 44232.604068779656)]:
        npt.assert_almost_equal(sum(mst(x, y).values()), ref)


def _complete_graph_mst_length(x, y):
    d = np.hypot(x - x[:, np.newaxis], y - y[:, np.newaxis])
    return minimum_spanning_tree(d).sum()


def _assert_spanning_tree(edges, lengths, n):
    m = max(n - 1, 0)
    assert edges.shape == (m, 2) and lengths.shape == (m,)
    assert np.all(edges[:, 0] < edges[:, 1])
    if n > 1:
        graph = coo_array((np.ones(n - 1), edges.T), shape=(n, n))
        assert connected_components(graph, directed=False)[0] == 1


@pytest.mark.parametrize('n', [3, 4, 10, 100, 500])
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_mst_matches_complete_graph(n, seed):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 5000, (2, n))
    edges, lengths = mst_edges(x, y)
    _assert_spanning_tree(edges, lengths, n)
    i, j = edges.T
    npt.assert_allclose(lengths, np.hypot(x[i] - x[j], y[i] - y[j]))
    npt.assert_allclose(lengths.sum(), _complete_graph_mst_length(x, y))
    npt.assert_allclose(sum(mst(x, y).values()), lengths.sum())


def test_mst_regular_grid():
    x, y = [v.ravel() for v in np.meshgrid(np.arange(7) * 500., np.arange(5) * 400.)]
    edges, lengths = mst_edges(x, y)
    _assert_spanning_tree(edges, lengths, len(x))
    npt.assert_allclose(lengths.sum(), 7 * 4 * 400 + 6 * 500)  # all 400 m links, 6 of 500 m


@pytest.mark.parametrize('x,y,ref', [
    ([], [], 0),
    ([10.], [20.], 0),
    ([0., 300.], [0., 400.], 500),
    ([0., 300., 0.], [0., 400., 0.], 500),  # coincident points
    ([0., 0., 0.], [0., 0., 0.], 0),
    ([0., 100., 250., 450.], [0., 100., 250., 450.], 450 * np.sqrt(2)),  # collinear
    ([450., 0., 250., 100.], [450., 0., 250., 100.], 450 * np.sqrt(2)),
    ([0., 100., 100., 250., 0.], [0., 100., 100., 250., 0.], 250 * np.sqrt(2)),  # collinear and coincident
])
def test_mst_degenerate(x, y, ref):
    edges, lengths = mst_edges(x, y)
    _assert_spanning_tree(edges, lengths, len(x))
    npt.assert_allclose(lengths.sum(), ref)


def test_mst_coincident_points():
    rng = np.random.default_rng(3)
    x, y = rng.uniform(0, 5000, (2, 30))
    x2, y2 = np.concatenate((x, x[[0, 5, 5, 7]])), np.concatenate((y, y[[0, 5, 5, 7]]))
    edges, lengths = mst_edges(x2, y2)
    _assert_spanning_tree(edges, lengths, len(x2))
    npt.assert_allclose(lengths.sum(), _complete_graph_mst_length(x, y))


def test_mst_nearly_coincident_points():
    # qhull leaves out points within about 1e-10 m of another one
    rng = np.random.default_rng(7)
    x, y = rng.uniform(0, 5000, (2, 30))
    x2, y2 = np.append(x, x[3] + 1e-12), np.append(y, y[3])
    edges, lengths = mst_edges(x2, y2)
    _assert_spanning_tree(edges, lengths, len(x2))
    npt.assert_allclose(lengths.sum(), _complete_graph_mst_length(x, y))


def _elnet_length_problem(x, y):
    prob = om.Problem()
    prob.model.add_subsystem('elnet', ElNetLength(n_wt=len(x)), promotes=['*'])
    prob.setup()
    prob.set_val('x', x)
    prob.set_val('y', y)
    prob.run_model()
    return prob


def test_elnet_length_partials():
    rng = np.random.default_rng(5)
    x, y = rng.uniform(0, 5000, (2, 40))
    prob = _elnet_length_problem(x, y)
    npt.assert_allclose(prob.get_val('elnet_length'), _complete_graph_mst_length(x, y))
    check = prob.check_partials(out_stream=None, method='fd', form='central', step=1e-4)
    assert_check_partials(check, atol=1e-6, rtol=1e-6)


def test_elnet_length_partials_coincident():
    # turbines 0 and 1 coincide; a zero-length edge must not produce nan
    x, y = np.array([0., 0., 400., 0.]), np.array([0., 0., 0., 300.])
    prob = _elnet_length_problem(x, y)
    npt.assert_allclose(prob.get_val('elnet_length'), 700)
    totals = prob.compute_totals('elnet_length', ['x', 'y'])
    npt.assert_allclose(totals['elnet_length', 'x'], [[-1, 0, 1, 0]])
    npt.assert_allclose(totals['elnet_length', 'y'], [[-1, 0, 0, 1]])
