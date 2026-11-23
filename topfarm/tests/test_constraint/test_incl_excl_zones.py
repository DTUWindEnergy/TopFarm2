import pytest
import numpy as np

from topfarm.constraint_components.boundary import (
    InclusionZone,
    ExclusionZone,
    MultiPolygonBoundaryComp,
)
from topfarm.constraint_components.boundary import TurbineSpecificBoundaryComp
from py_wake.wind_turbines import WindTurbines
from py_wake.wind_turbines.power_ct_functions import CubePowerSimpleCt


@pytest.mark.parametrize(
    "point, is_violation",
    [
        ([5, 50], True),  # Too close to left boundary
        ([95, 50], True),  # Too close to right boundary
        ([50, 5], True),  # Too close to bottom boundary
        ([50, 95], True),  # Too close to top boundary
        ([20, 20], False),  # Valid point
        ([80, 80], False),  # Valid point
    ],
)
def test_dist2wt_inclusion_zone(point, is_violation):
    """Test that turbines respect minimum distance from inclusion zone boundary"""
    square_inclusion_zone = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    dist2wt = 10
    zones = [InclusionZone(square_inclusion_zone, dist2wt=lambda: dist2wt)]
    n_wt = 5
    comp = MultiPolygonBoundaryComp(n_wt=n_wt, zones=zones)
    x = point[0]
    y = point[1]
    x_arr = np.array([x] * n_wt)
    y_arr = np.array([y] * n_wt)
    distances = comp.distances(x_arr, y_arr)
    if is_violation:
        assert np.any(
            distances < 0
        ), f"Point ({x},{y}) should violate boundary constraint; Distances {distances};"
    else:
        assert np.all(
            distances >= 0
        ), f"Point ({x},{y}) should not violate boundary constraint"


@pytest.mark.parametrize(
    "point, is_violation",
    [
        ([30, 30], True),  # Too close to exclusion zone
        ([70, 30], True),  # Too close to exclusion zone
        ([50, 70], True),  # Too close to exclusion zone
        ([10, 10], False),  # Valid point
        ([90, 90], False),  # Valid point
        ([50, 20], True),  # Too close to exclusion zone
    ],
)
def test_dist2wt_exclusion_zone(point, is_violation):
    """Test that turbines respect minimum distance from exclusion zone boundary"""
    dist2wt = 10
    square_inclusion_zone = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    triangle_exclusion_zone = np.array([[25, 25], [75, 25], [50, 75]])
    zones = [
        InclusionZone(square_inclusion_zone),
        ExclusionZone(triangle_exclusion_zone, dist2wt=lambda: dist2wt),
    ]
    n_wt = 5

    comp = MultiPolygonBoundaryComp(n_wt=n_wt, zones=zones)

    # Test points near exclusion zone
    (x, y) = point
    x_arr = np.array([x] * n_wt)
    y_arr = np.array([y] * n_wt)
    distances = comp.distances(x_arr, y_arr)

    if is_violation:
        assert np.any(
            distances < 0
        ), f"Point ({x},{y}) should violate exclusion zone constraint"
    else:
        assert np.all(
            distances >= 0
        ), f"Point ({x},{y}) should not violate exclusion zone constraint"


def test_dist2wt_line_exclusion():
    """Test that turbines respect minimum distance from line exclusion zone"""
    dist2wt = 10

    square_inclusion_zone = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    line_exclusion_zone = np.array([[0, 50], [100, 50]])

    zones = [
        InclusionZone(square_inclusion_zone),
        ExclusionZone(
            line_exclusion_zone, dist2wt=lambda: dist2wt, geometry_type="line"
        ),
    ]
    n_wt = 5

    comp = MultiPolygonBoundaryComp(n_wt=n_wt, zones=zones)

    # Test points near line
    test_points = [
        ([50, 55], True),  # Too close to line
        ([50, 45], True),  # Too close to line
        ([50, 70], False),  # Valid point
        ([50, 30], False),  # Valid point
        ([25, 55], True),  # Too close to line
        ([75, 45], True),  # Too close to line
    ]

    for (x, y), should_violate in test_points:
        x_arr = np.array([x] * n_wt)
        y_arr = np.array([y] * n_wt)
        distances = comp.distances(x_arr, y_arr)

        if should_violate:
            assert np.any(
                distances < 0
            ), f"Point ({x},{y}) should violate line exclusion constraint"
        else:
            assert np.all(
                distances >= 0
            ), f"Point ({x},{y}) should not violate line exclusion constraint"


@pytest.mark.parametrize(
    "point, is_violation",
    [
        ([25, 25], True),  # On exclusion vertex
        ([50, 75], True),  # On exclusion vertex
        ([40, 25], True),  # On exclusion edge
        ([24, 24], False),  # Just outside exclusion
        ([51, 76], False),  # Just outside exclusion
    ],
)
def test_dist2wt_zero_distance(point, is_violation):
    """Test behavior when dist2wt is zero"""
    square = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    triangle = np.array([[25, 25], [75, 25], [50, 75]])

    zones = [InclusionZone(square), ExclusionZone(triangle, dist2wt=lambda: 0)]

    n_wt = 5
    comp = MultiPolygonBoundaryComp(n_wt=n_wt, zones=zones)

    (x, y) = point
    x_arr = np.array([x] * n_wt)
    y_arr = np.array([y] * n_wt)
    distances = comp.distances(x_arr, y_arr)

    if is_violation:
        assert np.any(
            distances <= 0
        ), f"Point ({x},{y}) should violate or be exactly on boundary"
    else:
        assert np.all(
            distances > 0
        ), f"Point ({x},{y}) should be strictly outside exclusion zone"





# fmt:off
D1 = 80
D2 = 120
H1 = 70
H2 = 110
def dist2wt_h(D, H):
    return (130 - H) // 4 # type 0 - (130-70)//4 = 15, type 1 - (130-110)//4 = 5
def dist2wt_d(D, H):
    return (20 + D) // 10 # type 0 - (20+80)//10 = 10, type 1 - (20+120)//10 = 14 
def dist2wt_dh(D, H):
    return (D + H) // 20 # type 0 - (80+70)//20 = 7, type 1 - (120+110)//20 = 11
def dist2wt_scalar():
    return 12
# fmt:on


@pytest.mark.parametrize(
    "point, wt_type, is_violation, dist2wt",
    [
        # type 0 violations
        [(10, 10), 0, True, dist2wt_h],  # Too close to inclusion
        [(5, 5), 0, True, dist2wt_d],  # Too close to inclusion
        [(5, 5), 0, True, dist2wt_dh],  # Too close to inclusion
        [(5, 5), 0, True, dist2wt_scalar],  # Too close to inclusion
        [(40, 40), 0, True, dist2wt_h],  # Too close to exclusion
        [(41, 41), 0, True, dist2wt_d],  # Too close to exclusion
        [(45, 45), 0, True, dist2wt_dh],  # Too close to exclusion
        [(39, 39), 0, True, dist2wt_scalar],  # Too close to exclusion
        # type 1 violations
        [(4, 4), 1, True, dist2wt_h],  # Too close to inclusion
        [(5, 5), 1, True, dist2wt_d],  # Too close to inclusion
        [(5, 5), 1, True, dist2wt_dh],  # Too close to inclusion
        [(5, 5), 1, True, dist2wt_scalar],  # Too close to inclusion
        [(46, 46), 1, True, dist2wt_h],  # Too close to exclusion
        [(41, 41), 1, True, dist2wt_d],  # Too close to exclusion
        [(45, 45), 1, True, dist2wt_dh],  # Too close to exclusion
        [(39, 39), 1, True, dist2wt_scalar],  # Too close to exclusion
        # type 0 valid points
        [(16, 16), 0, False, dist2wt_h],
        [(20, 20), 0, False, dist2wt_d],
        [(20, 20), 0, False, dist2wt_dh],
        [(20, 20), 0, False, dist2wt_scalar],
        [(34, 34), 0, False, dist2wt_h],
        [(39, 39), 0, False, dist2wt_d],
        [(35, 35), 0, False, dist2wt_dh],
        [(15, 37), 0, False, dist2wt_scalar],
        # type 1 valid points
        [(10, 10), 1, False, dist2wt_h],
        [(15, 15), 1, False, dist2wt_d],
        [(15, 15), 1, False, dist2wt_dh],
        [(15, 15), 1, False, dist2wt_scalar],
        [(45, 45), 1, False, dist2wt_h],
        [(20, 20), 1, False, dist2wt_d],
        [(87, 87), 1, False, dist2wt_dh],
        [(31, 87), 1, False, dist2wt_scalar],
    ],
)
def test_turbine_specific_dist2wt(point, wt_type, is_violation, dist2wt):
    """Test turbine-specific distances from boundaries"""
    square_incl = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    square_excl = np.array([[50, 50], [75, 50], [75, 75], [50, 75]])
    zones = [
        InclusionZone(square_incl, dist2wt=dist2wt),
        ExclusionZone(square_excl, dist2wt=dist2wt),
    ]
    wts = WindTurbines(
        names=["tb1", "tb2"],
        diameters=[D1, D2],
        hub_heights=[H1, H2],
        powerCtFunctions=[
            CubePowerSimpleCt(
                ws_cutin=3,
                ws_cutout=25,
                ws_rated=12,
                power_rated=2000,
                power_unit="kW",
                ct=8 / 9,
                additional_models=[],
            ),
            CubePowerSimpleCt(
                ws_cutin=3,
                ws_cutout=25,
                ws_rated=12,
                power_rated=3000,
                power_unit="kW",
                ct=8 / 9,
                additional_models=[],
            ),
        ],
    )
    comp = TurbineSpecificBoundaryComp(n_wt=1, wind_turbines=wts, zones=zones)

    x, y = point
    distances = comp.distances(
        np.array([x]),
        np.array([y]),
        type=np.array([wt_type]),
    )
    if is_violation:
        assert np.any(
            distances < 0
        ), f"Point ({x},{y}) should violate boundary with distances {distances}"
    else:
        assert np.all(
            distances >= 0
        ), f"Point ({x},{y}) should not violate boundary with distances {distances}"


def test_non_implemented_zone_geom_type():
    square = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    zones = [InclusionZone(square, geometry_type="NON_EXISTENT")]
    with pytest.raises(NotImplementedError):
        comp = MultiPolygonBoundaryComp(n_wt=1, zones=zones)
        point = (50, 50)
        (x, y) = point
        x_arr = np.array([x])
        y_arr = np.array([y])
        _ = comp.distances(x_arr, y_arr)


def test_weird_return_from_dist2wt():
    square = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
    zones = [InclusionZone(square, geometry_type="polygon", dist2wt=lambda: "weird")]
    with pytest.raises(ValueError):
        comp = MultiPolygonBoundaryComp(n_wt=1, zones=zones)
        point = (50, 50)
        (x, y) = point
        x_arr = np.array([x])
        y_arr = np.array([y])
        _ = comp.distances(x_arr, y_arr)


def two_type_problem():
    """Turbines of two sizes kept one rotor diameter away from an exclusion zone."""
    from topfarm import TopFarmProblem
    from topfarm.constraint_components.boundary import XYBoundaryConstraint
    from topfarm.cost_models.cost_model_wrappers import CostModelComponent

    pct = CubePowerSimpleCt(ws_cutin=3, ws_cutout=25, ws_rated=12, power_rated=2000,
                            power_unit="kW", ct=8 / 9, additional_models=[])
    wts = WindTurbines(names=["small", "large"], diameters=[10, 20], hub_heights=[10, 20],
                       powerCtFunctions=[pct, pct])
    zones = [
        InclusionZone(np.array([[0, 0], [100, 0], [100, 100], [0, 100]])),
        ExclusionZone(np.array([[40, 40], [60, 40], [60, 60], [40, 60]]), dist2wt=lambda D: D),
    ]
    # turbines 0 and 1 are at the same place, 15 m from the exclusion zone; turbine 2 is 10 m
    # from the inclusion zone's edge
    x, y, types = np.array([25.0, 25.0, 90.0]), np.array([50.0, 50.0, 30.0]), np.array([0, 1, 1])
    return TopFarmProblem(
        design_vars={"x": x, "y": y, "type": (types, 0, 1)},
        cost_comp=CostModelComponent(input_keys=["x", "y"], n_wt=3,
                                     cost_function=lambda x, y: float(np.sum(x))),
        constraints=[XYBoundaryConstraint(zones, boundary_type="turbine_specific", turbines=wts)],
    )


def test_turbine_specific_constraint_in_problem():
    """The problem's types select each turbine's boundary"""
    tf = two_type_problem()
    tf.evaluate()
    assert isinstance(tf.model.constraint_group.xy_bound_comp, TurbineSpecificBoundaryComp)
    # 15 m from the exclusion zone: 5 m to spare for the small turbine (D=10), 5 m too close for
    # the large one (D=20); the inclusion zone has no buffer
    np.testing.assert_allclose(tf["boundaryDistances"], [5, -5, 10])

    tf.evaluate({"x": np.array([25.0, 25.0, 95.0]), "type": np.array([1, 0, 0])})
    np.testing.assert_allclose(tf["boundaryDistances"], [-5, 5, 5])


@pytest.mark.xfail(strict=True, reason="calc_distance_and_gradients caches a view of the type input "
                   "(np.asarray), so the cache sees the new types as the cached ones and returns the "
                   "distances of the old types")
def test_turbine_specific_constraint_new_types_same_positions():
    tf = two_type_problem()
    tf.evaluate()
    tf.evaluate({"type": np.array([1, 0, 0])})
    np.testing.assert_allclose(tf["boundaryDistances"], [-5, 5, 10])


@pytest.mark.xfail(strict=True, reason="compute_partials doesn't pass the turbine types to "
                   "gradients(), so every turbine gets the gradient of the type-0 boundary")
def test_turbine_specific_constraint_partials():
    tf = two_type_problem()
    # move turbine 2 next to a corner of the exclusion zone, where the small and large turbines'
    # nearest edges differ
    tf.evaluate({"x": np.array([25.0, 25.0, 85.0]), "y": np.array([50.0, 50.0, 85.0])})
    data = tf.check_partials(includes="*xy_bound_comp*", compact_print=True, out_stream=None)
    comp_data = data["constraint_group.xy_bound_comp"]
    for wrt in ["x", "y"]:
        assert comp_data["boundaryDistances", wrt]["abs error"].forward < 1e-4


def test_turbine_specific_requires_turbines():
    from topfarm.constraint_components.boundary import XYBoundaryConstraint

    zones = [InclusionZone(np.array([[0, 0], [100, 0], [100, 100], [0, 100]]))]
    with pytest.raises(ValueError, match="requires a 'turbines' keyword"):
        XYBoundaryConstraint(zones, boundary_type="turbine_specific")


def test_turbine_specific_plot():
    import matplotlib.pyplot as plt

    tf = two_type_problem()
    comp = tf.model.constraint_group.xy_bound_comp
    _, ax = plt.subplots()
    comp.plot(ax)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "small boundary", "large boundary", "Original"]
    # per type, the inclusion zone's outline and the exclusion zone buffered by the type's diameter
    for n, half_width in enumerate([20, 30]):
        bounds = comp.ts_merged_xy_boundaries[n]
        excl = np.asarray(next(b for b, incl in bounds if not incl))
        np.testing.assert_allclose([excl[:, 0].min(), excl[:, 0].max()], [50 - half_width, 50 + half_width])
    # the zones as given, closed
    originals = [line for line in ax.lines if line.get_linestyle() == "-."]
    assert len(originals) == 2
    np.testing.assert_array_equal(originals[1].get_xydata()[[0, -1]], [[40, 40], [40, 40]])


def test_multi_polygon_plot():
    import matplotlib.pyplot as plt

    zones = [
        InclusionZone(np.array([[0, 0], [100, 0], [100, 100], [0, 100]])),
        ExclusionZone(np.array([[10, 10], [20, 10], [20, 20], [10, 20]]), dist2wt=5),
        ExclusionZone(np.array([[60, 60], [80, 60], [80, 80], [60, 80]]), dist2wt=5),
    ]
    comp = MultiPolygonBoundaryComp(n_wt=1, zones=zones)
    _, ax = plt.subplots()
    comp.plot(ax)
    # one legend entry per kind of zone, however many zones there are
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "Original boundary", "Inclusion", "Exclusion"]
    # an outline and a buffered, filled polygon per zone: green inside, red excluded
    assert len(ax.lines) == 6
    assert [p.get_facecolor()[:3] for p in ax.patches] == [(0, 0.5019607843137255, 0), (1, 0, 0), (1, 0, 0)]
    buffered = [line for line in ax.lines if line.get_linestyle() == "-"]
    np.testing.assert_allclose([b.get_xdata().min() for b in buffered], [0, 5, 55])
