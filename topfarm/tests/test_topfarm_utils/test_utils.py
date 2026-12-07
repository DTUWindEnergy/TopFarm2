import matplotlib.pyplot as plt
import numpy as np
import pytest

from topfarm.utils import (
    smart_start,
    _neighbourhood_mean_matrix,
    SmoothMax,
    SmoothMin,
    StrictMax,
    StrictMin,
    LogSumExpMax,
    LogSumExpMin,
    _np2scalar,
    is_number,
    plot_list_recorder,
    regular_generic_layout,
    regular_generic_layout_gradients,
)
from topfarm.tests import npt
from topfarm import TopFarmProblem
from topfarm.easy_drivers import EasyScipyOptimizeDriver
from topfarm.constraint_components.boundary import CircleBoundaryConstraint
from topfarm.constraint_components.spacing import SpacingConstraint, SpacingTypeConstraint
from topfarm.cost_models.py_wake_wrapper import PyWakeAEPCostModelComponent

from py_wake.examples.data import hornsrev1
from py_wake.deficit_models.noj import NOJ
from py_wake.examples.data.iea37._iea37 import IEA37Site
from py_wake.site._site import UniformSite
from py_wake.wind_turbines import WindTurbines
from py_wake.wind_turbines.power_ct_functions import CubePowerSimpleCt


def egg_tray_map():
    x = np.arange(0, 20, 0.1)
    y = np.arange(0, 10, 0.1)
    YY, XX = np.meshgrid(y, x)
    val = np.sin(XX) + np.sin(YY)
    return XX, YY, val


def types_map():
    x = np.arange(0, 40, 0.1)
    y = np.arange(0, 20, 0.1)
    YY, XX = np.meshgrid(y, x)
    val = np.ones((4, ) + XX.shape) * (np.sin(XX) + np.sin(YY))
    val[0, :] *= 16
    val[1, :] *= 9
    val[2, :] *= 4
    return XX, YY, val


def tests_smart_start():
    xs_ref = [1.6, 14.1, 1.6, 7.9, 14.1, 7.9, 19.9, 19.9, 7.8, 5.8, 14.2,
              5.8, 1.5, 16.2, 16.2, 1.6, 3.7, 14.1, 7.9, 3.7]
    ys_ref = [1.6, 1.6, 7.9, 1.6, 7.9, 7.9, 1.6, 7.9, 5.8, 7.8, 5.8, 1.5, 5.8, 7.8, 1.5, 3.7, 1.6, 3.7, 3.7, 7.9]
    N_WT = 20
    min_space = 2.1

    XX, YY, val = egg_tray_map()
    xs, ys = smart_start(XX, YY, val, N_WT, min_space, seed=0)

    if 0:
        import matplotlib.pyplot as plt
        plt.contourf(XX, YY, val, 100)
        for i in range(N_WT):
            circle = plt.Circle((xs[i], ys[i]), min_space / 2, color='b', fill=False)
            plt.gcf().gca().add_artist(circle)
            plt.plot(xs[i], ys[i], 'rx')
        print(np.round(xs, 1).tolist())
        print(np.round(ys, 1).tolist())

        plt.axis('equal')
        plt.show()
    npt.assert_array_almost_equal([xs, ys], [xs_ref, ys_ref])


def tests_smart_start_types():
    xs_ref = [26.7, 26.7, 1.6, 39.3, 1.6, 14.1, 39.3, 14.1, 33.0, 20.4, 7.9, 33.0, 20.4, 7.9, 20.4, 20.4, 20.4, 20.4, 33.0, 33.0]
    ys_ref = [1.6, 14.1, 1.6, 1.6, 14.1, 1.6, 14.1, 14.1, 7.9, 7.9, 7.9, 19.9, 19.9, 19.9, 15.7, 0.0, 3.2, 12.5, 15.8, 3.3]
    N_WT = 20
    min_space = np.array([8, 6, 4, 2]) * 1.3
    XX, YY, val = types_map()
    types = [0, 1, 2, 3]
    xs, ys, type_i = smart_start(XX, YY, val, N_WT, min_space, seed=0, types=types)
    npt.assert_array_almost_equal([xs, ys], [xs_ref, ys_ref])
    if 0:
        import matplotlib.pyplot as plt
        plt.contourf(XX, YY, val[0], 100)
        for i in range(N_WT):
            circle = plt.Circle((xs[i], ys[i]), min_space[type_i[i]] / 2, color='b', fill=False)
            plt.gcf().gca().add_artist(circle)
            plt.plot(xs[i], ys[i], 'rx')
        plt.axis('equal')


def tests_smart_start_random():
    xs_ref = [14.2, 1.6, 8.1, 7.7, 14.1, 1.1, 19.8, 19.4, 3.2, 14.4,
              6.2, 16.1, 12.1, 1.1, 9.9, 16.3, 7.9, 7.9, 3.3, 12.0]
    ys_ref = [1.6, 8.2, 1.8, 7.8, 7.5, 1.6, 7.9, 2.0, 1.0, 9.6, 0.7, 8.2, 1.7, 6.1, 8.1, 1.7, 9.9, 5.7, 6.9, 7.7]

    N_WT = 20
    min_space = 2.1
    XX, YY, val = egg_tray_map()
    np.random.seed(0)

    with pytest.raises(expected_exception=ValueError):
        xs, ys = smart_start(XX, YY, val, N_WT, min_space, random_pct=101, seed=0)
    xs, ys = smart_start(XX, YY, val, N_WT, min_space, random_pct=1, seed=0, plot=False)

    if 0:
        import matplotlib.pyplot as plt
        plt.contourf(XX, YY, val, 100)
        plt.plot(XX, YY, ',k')
        for i in range(N_WT):
            circle = plt.Circle((xs[i], ys[i]), min_space / 2, color='b', fill=False)
            plt.gcf().gca().add_artist(circle)
            plt.plot(xs[i], ys[i], 'rx')
        print(np.round(xs, 1).tolist())
        print(np.round(ys, 1).tolist())

        plt.axis('equal')
        plt.show()
    npt.assert_array_almost_equal([xs, ys], [xs_ref, ys_ref])


def tests_smart_start_no_feasible():
    XX, YY, val = egg_tray_map()
    N_WT = 20
    min_space = 5.1

    with pytest.raises(Exception, match="No feasible positions for wt 8"):
        xs, ys = smart_start(XX, YY, val, N_WT, min_space)


@pytest.mark.parametrize('spacing,radius', [(10, 40), (0.1, 0.5), (7.3, 3 * 7.3)])
def test_neighbourhood_mean_matches_brute_force(spacing, radius):
    XX, YY = np.meshgrid(np.arange(0, 30 * spacing, spacing), np.arange(0, 20 * spacing, spacing))
    x, y = XX.ravel(), YY.ravel()
    z = np.random.default_rng(1).standard_normal((x.size, 2))
    # every point within radius, those at exactly radius (e.g. (40, 0) and (24, 32) from a point on the 10 m
    # grid) included, up to rounding of the distances
    within = np.hypot(x - x[:, None], y - y[:, None]) <= radius * (1 + 1e-9)
    ref = np.array([z[ind].mean(0) for ind in within])
    npt.assert_allclose(_neighbourhood_mean_matrix(x, y, radius) @ z, ref, rtol=1e-12, atol=1e-12)


def test_smart_start_radius_with_array_ZZ():
    XX, YY, _ = egg_tray_map()
    XX, YY = XX[::2, ::2], YY[::2, ::2]

    def ZZ(x, y, xs=None, ys=None):
        # egg tray (max 2) with a one-point spike of 5 at (5, 5), which the averaging over radius removes
        return np.where(np.hypot(x - 5, y - 5) < 0.05, 5, np.sin(x) + np.sin(y))

    assert smart_start(XX, YY, ZZ(XX, YY), 3, 2.1, seed=0)[0][0] == pytest.approx(5)
    xs, ys = smart_start(XX, YY, ZZ(XX, YY), 3, 2.1, radius=0.5, seed=0)
    assert xs[0] != pytest.approx(5)
    npt.assert_array_equal([xs, ys], smart_start(XX, YY, ZZ, 3, 2.1, radius=0.5, seed=0))


def test_smart_start_radius_with_types():
    XX, YY, val = types_map()
    min_space = np.array([8, 6, 4, 2]) * 1.3
    xs, ys, ts = smart_start(XX, YY, val, 10, min_space, radius=0.5, seed=0, types=[0, 1, 2, 3])
    assert len(xs) == 10
    # every pair at least the mean of the two types' minimum spacings apart
    for i in range(10):
        for j in range(i):
            assert np.hypot(xs[i] - xs[j], ys[i] - ys[j]) >= (min_space[ts[i]] + min_space[ts[j]]) / 2


def test_smart_start_radius_counts_points_where_no_turbine_can_go():
    """The average within radius includes the points that aren't candidates: a turbine at the edge of the
    candidates has part of its neighbourhood over them"""
    XX, YY = np.meshgrid(np.arange(0, 10.01, 0.5), np.arange(0, 10.01, 0.5))
    # values rise towards x = 3, except a poor strip at x < 2.5, where no turbine may stand
    ZZ = np.where(XX < 2.5, -10, -np.abs(XX - 3))
    candidates = XX >= 2.5
    # without averaging, the best point is x = 3
    assert smart_start(XX, YY, ZZ, 1, 1, seed=0, candidates=candidates)[0][0] == 3
    # averaged over a radius of 1, x = 3 has the strip within its radius, so a point further right is chosen
    xs, _ = smart_start(XX, YY, ZZ, 1, 1, radius=1, seed=0, candidates=candidates)
    assert xs[0] > 3
    # averaged over the candidates only, the strip would be invisible, and the edge next to it would even look
    # best, since its average would lose its poorer neighbours
    xs_only, _ = smart_start(XX[candidates], YY[candidates], ZZ[candidates], 1, 1, radius=1, seed=0)
    assert xs_only[0] == 2.5


def test_problem_smart_start_filters_beyond_radius_outside_boundary():
    """TopFarmProblem.smart_start keeps points up to radius outside the boundary for the averaging within radius
    and drops points farther outside"""
    from topfarm.cost_models.dummy import DummyCost

    XX, YY = np.meshgrid(np.arange(-3, 3.01, 0.5), np.arange(-3, 3.01, 0.5))
    evaluated = []

    def zz(x, y, xs=None, ys=None):
        evaluated.append((x.copy(), y.copy()))
        return -(x ** 2 + y ** 2)

    tf = TopFarmProblem(
        design_vars={'x': [0.0], 'y': [0.0]},
        cost_comp=DummyCost(np.array([[0.0, 0.0]]), ['x', 'y']),
        constraints=[CircleBoundaryConstraint((0, 0), 1.0)],
    )
    radius = 0.5
    tf.smart_start(XX, YY, zz, radius=radius, seed=0, show_progress=False)
    eval_x, eval_y = evaluated[0]
    assert np.all(np.hypot(eval_x, eval_y) <= 1.0 + radius * (1 + 1e-9))
    assert np.any(np.hypot(eval_x, eval_y) > 1.0)
    assert np.hypot(tf['x'][0], tf['y'][0]) <= 1.0

    # also works when ZZ is an array
    tf.smart_start(XX, YY, -(XX ** 2 + YY ** 2), radius=radius, seed=0, show_progress=False)
    assert np.hypot(tf['x'][0], tf['y'][0]) <= 1.0


# The 10 m grid case asserts a wake-free layout, which the averaging within radius=40 finds for
# most seeds but not all (22 of 30 seeds 0-29), so it depends on its seed
@pytest.mark.parametrize('seed,radius,resolution,tol', [(0, 500, 10, 5),
                                                        (0, 2000, 100, 3)])
def test_smart_start_aep_map(seed, radius, resolution, tol):
    site = IEA37Site(16)
    n_wt = 4
    x, y = site.initial_position[:n_wt].T
    wd_lst = np.arange(0, 360, 45)
    ws_lst = [10]
    turbines = hornsrev1.HornsrevV80()
    site = UniformSite([1], .75)
    site.default_ws = ws_lst
    site.default_wd = wd_lst
    wfm = NOJ(site, turbines)
    aep_1wt = wfm([0], [0]).aep().sum()

    XX, YY = np.meshgrid(np.arange(-radius, radius, resolution), np.arange(-radius, radius, resolution))

    for ii in range(2):

        aep_comp = PyWakeAEPCostModelComponent(wfm, n_wt=n_wt)

        tf = TopFarmProblem(
            design_vars={'x': x, 'y': y},
            cost_comp=aep_comp,
            driver=EasyScipyOptimizeDriver(),
            constraints=[SpacingConstraint(160), CircleBoundaryConstraint((0, 0), radius)]
        )

        tf.smart_start(XX, YY, aep_comp.get_aep4smart_start(wd=wd_lst, ws=ws_lst), radius=40, plot=0, seed=seed, show_progress=[True, False][ii], random_pct=[100, 0][ii])
        tf.evaluate()

    if 0:
        wt_x, wt_y = tf['x'], tf['y']
        for i, _ in enumerate(wt_x, 1):
            print(wfm(wt_x[:i], wt_y[:i]).aep().sum(['wd', 'ws']))
        aep_comp.windFarmModel(wt_x, wt_y, ws=ws_lst, wd=wd_lst).flow_map().aep_xy().plot()
        print(tf.evaluate())
        # import matplotlib.pyplot as plt
        plt.plot(wt_x, wt_y, '2r')
        for c in tf.model.constraint_components:
            c.plot()
        plt.axis('equal')
        plt.show()
    npt.assert_almost_equal(aep_1wt * n_wt, tf['AEP'], tol)


def test_smart_start_aep_map_types(seed=3, radius=750, resolution=10):
    # 16 turbines, most with 400 m spacing, nearly fill the circle, and the greedy placement runs out of room
    # for some seeds (seed 1 since the AEP maps use each type's own hub height); seed 3 places all of them
    x_ref = [-220.0, 650.0, -60.0, 580.0, -160.0, -720.0, -600.0, 190.0, 130.0, -430.0, 470.0, -210.0, 380.0, -540.0, 730.0, 100.0]
    y_ref = [-190.0, 140.0, 730.0, -470.0, -730.0, 190.0, -450.0, 200.0, -450.0, 570.0, 580.0, 230.0, -170.0, -90.0, -170.0, -110.0]
    ts_ref = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0, 0]
    aep_ref = 100.21763198
    site = IEA37Site(16)
    n_wt = 16
    x, y = site.initial_position.T
    wd_lst = np.arange(0, 360, 20)
    ws_lst = [10]
    types = [0, 1, 2]
    init_types = n_wt * [0]
    turbines = WindTurbines(names=['T1', 'T2', 'T3'],
                            diameters=[60, 80, 100],
                            hub_heights=[60, 80, 100],
                            powerCtFunctions=[CubePowerSimpleCt(power_rated=200 * 60 ** 2, power_unit='W'),
                                              CubePowerSimpleCt(power_rated=200 * 80 ** 2, power_unit='W'),
                                              CubePowerSimpleCt(power_rated=200 * 100 ** 2, power_unit='W')],)
    min_space = 4 * np.array([60, 80, 100])
    site.default_ws = ws_lst
    site.default_wd = wd_lst
    wfm = NOJ(site, turbines)
    aep_comp = PyWakeAEPCostModelComponent(wfm, n_wt=n_wt, additional_input=[('type', init_types)], grad_method=None)

    tf = TopFarmProblem(
        design_vars={'x': x, 'y': y},
        cost_comp=aep_comp,
        driver=EasyScipyOptimizeDriver(),
        constraints=[SpacingTypeConstraint(min_space), CircleBoundaryConstraint((0, 0), radius)],
        ext_vars={'type': init_types}
    )
    xs = np.arange(-radius, radius, resolution)
    ys = np.arange(-radius, radius, resolution)
    XX, YY = np.meshgrid(xs, ys)

    xs, ys, ts = tf.smart_start(XX, YY, aep_comp.get_aep4smart_start(wd=wd_lst, ws=ws_lst), seed=seed, types=types)
    tf.evaluate()

    if 0:
        wt_x, wt_y = tf['x'], tf['y']
        plt.figure()
        aep_comp.windFarmModel(wt_x, wt_y, ws=ws_lst, wd=wd_lst, type=ts).flow_map().aep_xy(type=1).plot()
        plt.plot(wt_x, wt_y, '2r')
        for c in tf.model.constraint_components:
            c.plot()
        plt.axis('equal')
        plt.show()
    npt.assert_array_almost_equal([xs, ys, ts], [x_ref, y_ref, ts_ref])
    assert tf['AEP'] >= aep_ref


@pytest.mark.parametrize('max_func,scaling,ref',
                         [
                             (StrictMax(), 1, [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]),
                             (StrictMin(), 1, [0, .1, .2, .3, .4, .5]),
                             (SmoothMax(.1), 1, [1.0, 0.9, 0.8, 0.69, 0.58, 0.5]),
                             (SmoothMax(.2), 1, [0.99, 0.89, 0.77, 0.65, 0.55, 0.5]),
                             (SmoothMax(100), 1000, [999.95, 899.73, 798.52, 692.81, 576.16, 500.0]),
                             (SmoothMax(50), 1000, [1000.0, 900.0, 800.0, 699.87, 596.4, 500.0]),
                             (SmoothMax(1), 1000, [1000.0, 900.0, 800.0, 700.0, 600.0, 500.0]),
                             (SmoothMin(.1), 1, [0.0, 0.1, 0.2, 0.31, 0.42, 0.5]),
                             (SmoothMin(100), 1000, [0.05, 100.27, 201.48, 307.19, 423.84, 500.0]),
                             (SmoothMin(1), 1000, [0.0, 100.0, 200.0, 300.0, 400.0, 500.0]),
                             (LogSumExpMax(.1), 1, [1.0, 0.9, 0.8, 0.7, 0.61, 0.57]),
                             (LogSumExpMax(.2), 1, [1.0, 0.9, 0.81, 0.73, 0.66, 0.64]),
                             (LogSumExpMax(200), 1000, [1001.34, 903.63, 809.72, 725.39, 662.65, 638.63]),
                             (LogSumExpMin(.1), 1, [-0.0, 0.1, 0.2, 0.3, 0.39, 0.43]),

                         ])
def test_max_funcs(max_func, scaling, ref):

    def abmax(x):
        a, b = x * scaling, (1 - x) * scaling
        return a, b, max_func([a, b], 0), max_func.gradient([a, b], 0)

    def dmax_da_fd(x):
        a, b = x * scaling, (1 - x) * scaling
        step = 1e-6
        return (max_func([a + step, b], 0) - max_func([a, b], 0)) / step

    if 0:
        x = np.arange(0, 1, .01)
        a, b, m, (dm_da, _) = abmax(x)
        plt.title(str(max_func))
        plt.plot(x, a, label='a')
        plt.plot(x, b, label='b')
        plt.plot(x, m, label='max')
        dmax_fd = dmax_da_fd(x)
        plt.plot(x, dmax_fd * scaling, label=f'fd*{scaling}')
        plt.plot(x, dm_da * scaling, '--', label=f'dmax da*{scaling}')

        x = np.arange(0, .6, .1)
        a, b, m, (dm_da, _) = abmax(x)
        plt.plot(x, m, '.')
        print(list(np.round(m, 2)))
        plt.legend()
        plt.show()

    x = np.arange(0, .6, .1)
    a, b, m, _ = abmax(x)
    npt.assert_array_almost_equal(ref, m, 2)

    x = np.arange(0, 1, .01)
    a, b, m, (dm_da, _) = abmax(x)
    if max_func.__class__.__name__.startswith('Strict'):
        mask = (x < .49) | (x > .51)
    else:
        mask = slice(None)
    npt.assert_array_almost_equal(dmax_da_fd(x)[mask], dm_da[mask], 4)


def test_np2scalar():
    assert _np2scalar(np.array(5.0)) == 5.0
    assert _np2scalar(np.array([3.14])) == 3.14
    assert _np2scalar(np.array([[3.14]])) == 3.14
    assert _np2scalar(np.array([[[3.14]]])) == 3.14
    assert _np2scalar(np.float32(2.5)) == 2.5
    assert _np2scalar(np.float64(7.8)) == 7.8
    assert _np2scalar(np.int64(42)) == 42.0
    assert _np2scalar(np.bool_(True)) == 1.0
    assert _np2scalar(np.bool_(False)) == 0.0

    assert _np2scalar(np.array(5.0), int) == 5
    assert _np2scalar(np.array([3.0]), int) == 3

    assert _np2scalar(5) == 5.0
    assert _np2scalar(3.14) == 3.14
    assert _np2scalar(True) == 1.0

    try:
        _np2scalar(np.array([1, 2, 3]))
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_is_number():
    assert is_number(5) == True
    assert is_number(-1) == True
    assert is_number(3.14) == True
    assert is_number(np.int64(42)) == True
    assert is_number(np.float32(2.5)) == True
    assert is_number(np.float64(7.8)) == True
    assert is_number("string") == False
    assert is_number([1, 2, 3]) == False
    assert is_number(None) == False
    assert is_number(np.bool_(True)) == False


@pytest.mark.parametrize('n_wt, ratio, n_col, n_row', [
    (12, 1.0, 3, 4),  # full grid
    (13, 1.0, 4, 3),  # one turbine in an extra row
    (13, 0.5, 3, 4),
    (100, 1.25, 9, 11),
])
def test_regular_generic_layout(n_wt, ratio, n_col, n_row):
    sx, sy, stagger = 5., 4., 1.
    x, y = regular_generic_layout(n_wt, sx, sy, stagger, rotation=0, x0=20, y0=40, ratio=ratio)
    assert len(x) == n_wt
    npt.assert_array_almost_equal(np.unique(x.round(9)), 20 + sx * np.arange(n_col))
    # every other column is staggered
    full_rows = n_col * n_row
    npt.assert_array_almost_equal(y[:full_rows].reshape(n_row, n_col)[:, 0], 40 + sy * np.arange(n_row))
    npt.assert_array_almost_equal(np.diff(y[:full_rows].reshape(n_row, n_col)[0]), stagger * (-1) ** np.arange(n_col - 1))
    # the remaining turbines start a new row
    npt.assert_array_almost_equal(y[full_rows:] - y[full_rows - n_col:full_rows - n_col + n_wt - full_rows], sy)

    # rotating the layout about (x0, y0) keeps the distances to it
    x_r, y_r = regular_generic_layout(n_wt, sx, sy, stagger, rotation=35, x0=20, y0=40, ratio=ratio)
    npt.assert_array_almost_equal(np.hypot(x_r - 20, y_r - 40), np.hypot(x - 20, y - 40))


@pytest.mark.parametrize('n_wt, ratio', [(12, 1.0), (13, 1.0), (13, 0.5), (100, 1.25)])
def test_regular_generic_layout_gradients(n_wt, ratio):
    args = {'sx': 5., 'sy': 4., 'stagger': 1., 'rotation': 35.}
    gradients = regular_generic_layout_gradients(n_wt, **args, x0=20, y0=40, ratio=ratio)
    xy = regular_generic_layout(n_wt, **args, x0=20, y0=40, ratio=ratio)
    step = 1e-6
    for (dx, dy), wrt in zip(np.reshape(gradients, (3, 2, n_wt)), ['sx', 'sy', 'rotation']):
        xy_step = regular_generic_layout(n_wt, **{**args, wrt: args[wrt] + step}, x0=20, y0=40, ratio=ratio)
        npt.assert_array_almost_equal(dx, (xy_step[0] - xy[0]) / step, 5)
        npt.assert_array_almost_equal(dy, (xy_step[1] - xy[1]) / step, 5)


@pytest.mark.xfail(strict=True, raises=ValueError, reason="with ratio > 1, the turbines left over after "
                   "the full rows can fill a row or more, which the extra row doesn't handle")
def test_regular_generic_layout_long_remainder():
    # 5 rows of 2 turbines leave 2 turbines
    x, _ = regular_generic_layout(12, 5., 4., 0., rotation=0, ratio=2.0)
    assert len(x) == 12


def test_plot_list_recorder():
    from topfarm.cost_models.dummy import DummyCost
    tf = TopFarmProblem(
        design_vars={'x': ([0., 2.], -5, 5), 'y': ([0., 1.], -5, 5)},
        cost_comp=DummyCost(np.array([[1., 1.], [3., 0.]]), ['x', 'y']),
        driver=EasyScipyOptimizeDriver(disp=False, maxiter=5))
    _, _, recorder = tf.optimize()

    plot_list_recorder(recorder, dont_plot=['cost'])
    fig = plt.gcf()
    # a subplot per scalar series, against the iteration counter
    keys = recorder.keys()  # iterating the recorder itself doesn't give its keys
    expected = [k for k in keys if recorder[k].ndim == 1 and k not in
                ['cost', 'counter', 'plot_counter', 'iteration_coordinate', 'success', 'msg']]
    assert 'x' not in expected and len(expected) > 0
    assert [ax.get_title() for ax in fig.axes] == expected
    for ax, k in zip(fig.axes, expected):
        line, = ax.lines
        npt.assert_array_equal(line.get_xdata(), recorder['counter'])
        npt.assert_array_equal(line.get_ydata(), recorder[k])
