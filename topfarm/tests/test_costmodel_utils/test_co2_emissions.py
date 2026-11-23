import numpy as np

from topfarm.cost_models.co2_emissions.lca import (
    turbine_manufacturing_co2_innwind, turbine_manufacturing_co2_dtu, cable_manufacturing_co2,
    LCACostModelComponent,
)
from topfarm.cost_models.co2_emissions.om import (
    vessel_leg_co2, event_co2, om_co2_per_year, MAINTENANCE_CATEGORIES, OMCO2CostModelComponent,
)
from topfarm.cost_models.co2_emissions.displacement import (
    co2_displaced, CO2DisplacementComponent, co2_displaced_reverse_merit_order,
    CO2DisplacementMeritOrderComponent,
)
from topfarm.cost_models.co2_emissions.metrics import carbon_intensity, carbon_payback_years
from topfarm.cost_models.cost_model_wrappers import CostModelComponent
from topfarm._topfarm import TopFarmProblem, TopFarmGroup
from topfarm.constraint_components.boundary import XYBoundaryConstraint
from topfarm.constraint_components.spacing import SpacingConstraint
from topfarm.easy_drivers import EasyScipyOptimizeDriver
from topfarm.plotting import NoPlot


RATED_POWER_KW = 10000.0
ROTOR_DIAMETER_M = 178.3


def test_turbine_manufacturing_co2_innwind_positive_and_scales_with_n_wt():
    co2_1 = turbine_manufacturing_co2_innwind(RATED_POWER_KW, ROTOR_DIAMETER_M, n_wt=1)
    co2_4 = turbine_manufacturing_co2_innwind(RATED_POWER_KW, ROTOR_DIAMETER_M, n_wt=4)
    assert co2_1 > 0
    np.testing.assert_almost_equal(co2_4, co2_1 * 4)


def test_turbine_manufacturing_co2_dtu_same_order_of_magnitude_as_innwind():
    co2_innwind = turbine_manufacturing_co2_innwind(RATED_POWER_KW, ROTOR_DIAMETER_M, n_wt=1)
    co2_dtu = turbine_manufacturing_co2_dtu(RATED_POWER_KW, ROTOR_DIAMETER_M, n_wt=1,
                                            hub_height_m=119.0)
    assert co2_dtu > 0
    # different bottom-up models - only checking they land in the same ballpark (t CO2e/turbine)
    assert 0.1 < co2_dtu / co2_innwind < 10


def test_cable_manufacturing_co2_linear():
    assert cable_manufacturing_co2(0.0) == 0.0
    np.testing.assert_almost_equal(cable_manufacturing_co2(2000.0), 2 * cable_manufacturing_co2(1000.0))


def test_vessel_leg_co2_zero_duration():
    assert vessel_leg_co2(0.0, 1000.0) == 0.0
    assert vessel_leg_co2(10.0, 1000.0) > 0.0


def test_event_co2_zero_distance_and_monotonic():
    co2_near = event_co2('minor_repair', distance_to_port_km=0.0)
    co2_far = event_co2('minor_repair', distance_to_port_km=100.0)
    assert co2_near > 0  # on-site CO2 remains even with zero transit distance
    assert co2_far > co2_near  # farther transit adds more CO2


def test_event_co2_remote_reset_needs_no_vessel():
    assert event_co2('remote_reset', distance_to_port_km=50.0) == 0.0


def test_om_co2_per_year_all_categories_with_vessel_contribute():
    total = om_co2_per_year(distance_to_port_km=30.0, n_wt=1)
    vessel_categories = [c for c, p in MAINTENANCE_CATEGORIES.items() if p['vessel'] is not None]
    assert len(vessel_categories) > 0
    assert total > 0
    # scales linearly with n_wt for a fixed (scalar) distance
    np.testing.assert_almost_equal(
        om_co2_per_year(distance_to_port_km=30.0, n_wt=4),
        total * 4,
    )


def test_om_co2_per_year_per_turbine_distances_matches_scalar_sum():
    distances = np.array([10.0, 20.0, 30.0])
    total_array = om_co2_per_year(distance_to_port_km=distances, n_wt=3)
    total_manual = sum(om_co2_per_year(distance_to_port_km=d, n_wt=1) for d in distances)
    np.testing.assert_almost_equal(total_array, total_manual)


def test_co2_displaced_scalar_linear_in_power_and_factor():
    assert co2_displaced(0.0, 300.0) == 0.0
    np.testing.assert_almost_equal(co2_displaced(20.0, 300.0), 2 * co2_displaced(10.0, 300.0))
    np.testing.assert_almost_equal(co2_displaced(10.0, 600.0), 2 * co2_displaced(10.0, 300.0))


def test_co2_displaced_array_matches_sum_of_scalar_calls():
    power_t = np.array([10.0, 20.0, 30.0])
    factor_t = np.array([100.0, 200.0, 300.0])
    expected = sum(co2_displaced(p, f) for p, f in zip(power_t, factor_t))
    np.testing.assert_almost_equal(co2_displaced(power_t, factor_t), expected)


def test_carbon_intensity_sign():
    # displacement dominates manufacturing/O&M -> negative (net avoided) carbon intensity
    ci_negative = carbon_intensity(lca_co2=100.0, om_co2_lifetime=50.0, co2_displaced=1e6,
                                   aep_gwh_per_year=100.0, lifetime_years=25)
    assert ci_negative < 0
    # manufacturing/O&M dominates -> positive carbon intensity
    ci_positive = carbon_intensity(lca_co2=1e6, om_co2_lifetime=1e6, co2_displaced=100.0,
                                   aep_gwh_per_year=100.0, lifetime_years=25)
    assert ci_positive > 0


def test_co2_displaced_reverse_merit_order_saturates():
    # a single timestep: 100 MWh of oil and 100 MWh of gas are running
    genmix = {'oil': np.array([100.0]), 'gas': np.array([100.0])}
    emission_factors = {'oil': 700.0, 'gas': 400.0}
    order = ['oil', 'gas']

    # plant output below the oil generation -> only oil (the first, most expensive fuel) displaced
    displaced_small = co2_displaced_reverse_merit_order(
        np.array([50.0]), genmix, emission_factors, order)
    np.testing.assert_almost_equal(displaced_small, [50.0 * 700.0 / 1000.0])

    # plant output exceeds oil but not oil+gas -> all of oil, part of gas displaced
    displaced_mid = co2_displaced_reverse_merit_order(
        np.array([150.0]), genmix, emission_factors, order)
    expected_mid = (100.0 * 700.0 + 50.0 * 400.0) / 1000.0
    np.testing.assert_almost_equal(displaced_mid, [expected_mid])

    # plant output exceeds all fossil generation running -> saturates, no more is displaced
    displaced_saturated = co2_displaced_reverse_merit_order(
        np.array([500.0]), genmix, emission_factors, order)
    expected_saturated = (100.0 * 700.0 + 100.0 * 400.0) / 1000.0
    np.testing.assert_almost_equal(displaced_saturated, [expected_saturated])


def test_carbon_payback_years_reasonable_scale():
    # a realistic offshore wind farm should pay back its embodied manufacturing CO2 within a
    # small fraction of a typical 25-year lifetime
    payback = carbon_payback_years(lca_co2=19000.0, om_co2_annual=1000.0,
                                   aep_gwh_per_year=373.0, grid_emission_factor_g_per_kwh=300.0)
    assert 0 < payback < 1.0


def test_co2_displacement_mdf_and_merit_order_components_agree_with_functions():
    n_t = 24
    rng = np.random.default_rng(0)
    power_t = rng.uniform(0, 50, n_t)

    mdf_t = rng.uniform(100, 300, n_t)
    mdf_comp = CO2DisplacementComponent(n_wt=2, displacement_factor=mdf_t, power_key='power_t',
                                        lifetime_years=1)
    cost, extra = mdf_comp.cost_function(power_t=power_t)
    np.testing.assert_almost_equal(cost, co2_displaced(power_t, mdf_t))

    genmix = {'oil': rng.uniform(0, 30, n_t), 'gas': rng.uniform(0, 30, n_t)}
    emission_factors = {'oil': 700.0, 'gas': 400.0}
    order = ['oil', 'gas']
    merit_comp = CO2DisplacementMeritOrderComponent(
        n_wt=2, genmix=genmix, emission_factors=emission_factors, displacement_order=order,
        lifetime_years=1)
    cost2, extra2 = merit_comp.cost_function(power_t)
    expected = co2_displaced_reverse_merit_order(power_t, genmix, emission_factors, order).sum()
    np.testing.assert_almost_equal(cost2, expected)


boundary = [(0, 0), (2000, 0), (2000, 2000), (0, 2000)]
initial = np.array([[200, 200], [1800, 200], [200, 1800], [1800, 1800]])
n_wt = len(initial)


def test_co2_components_wired_into_topfarm_problem():
    """LCA + O&M + displacement components run together in a TopFarmGroup and can drive an
    optimization under finite-difference gradients."""
    port_xy = (-5000.0, -5000.0)

    def aep_func(x, y, **kwargs):
        return 20.0 + 0.0001 * np.sum(np.asarray(x) + np.asarray(y))

    aep_comp = CostModelComponent(
        input_keys=['x', 'y'], n_wt=n_wt, cost_function=aep_func,
        output_keys=[('aep', 0.0)], objective=False, output_unit='GWh',
    )

    def network_length_func(x, y, **kwargs):
        return float(np.hypot(np.diff(x), np.diff(y)).sum())

    network_length_comp = CostModelComponent(
        input_keys=['x', 'y'], n_wt=n_wt, cost_function=network_length_func,
        output_keys=[('network_length', 0.0)], objective=False, output_unit='m',
    )

    lca_comp = LCACostModelComponent(n_wt, RATED_POWER_KW, ROTOR_DIAMETER_M)
    om_comp = OMCO2CostModelComponent(n_wt, port_xy=port_xy)
    displacement_comp = CO2DisplacementComponent(n_wt, displacement_factor=300.0)

    def combined_objective(lca_co2, om_co2_lifetime, co2_displaced, **kwargs):
        return lca_co2 + om_co2_lifetime - co2_displaced

    objective_comp = CostModelComponent(
        input_keys=[('lca_co2', 0.0), ('om_co2_lifetime', 0.0), ('co2_displaced', 0.0)],
        n_wt=n_wt, cost_function=combined_objective, output_keys=[('co2_objective', 0.0)],
        objective=True, maximize=False,
    )

    group = TopFarmGroup([aep_comp, network_length_comp, lca_comp, om_comp, displacement_comp,
                          objective_comp])

    tf = TopFarmProblem(
        design_vars=dict(zip('xy', initial.T)),
        cost_comp=group,
        constraints=[SpacingConstraint(100), XYBoundaryConstraint(boundary)],
        driver=EasyScipyOptimizeDriver(maxiter=5, disp=False),
        plot_comp=NoPlot(),
    )
    cost, state, recorder = tf.optimize()
    assert np.isfinite(cost)
    assert recorder['lca_co2'][-1] > 0
    assert recorder['om_co2_lifetime'][-1] > 0
    assert recorder['co2_displaced'][-1] > 0


def test_co2_displacement_example_data():
    """The packaged hourly example series load aligned, and displacement on them saturates at the
    emissions of all the fossil generation running"""
    from topfarm.examples.data.co2_displacement import (
        load_dk2_wind_and_genmix, load_dutch_wind_mdf, load_hkn_wind)

    ws_dk2, wd_dk2, genmix = load_dk2_wind_and_genmix()
    ws_nl, wd_nl = load_hkn_wind()
    mdf_nl = load_dutch_wind_mdf()
    for series in [ws_dk2, wd_dk2, *genmix.values(), ws_nl, wd_nl, mdf_nl]:
        assert series.shape == (8760,)
        assert np.all(np.isfinite(series))
    for ws, wd in [(ws_dk2, wd_dk2), (ws_nl, wd_nl)]:
        assert np.all((ws >= 0) & (ws < 40))
        assert np.all((wd >= 0) & (wd <= 360))
    assert sorted(genmix) == ['Fossil Gas', 'Fossil Hard coal', 'Fossil Oil']
    assert all(np.all(g >= 0) for g in genmix.values())

    emission_factors = {'Fossil Oil': 700.0, 'Fossil Gas': 450.0, 'Fossil Hard coal': 900.0}
    order = ['Fossil Oil', 'Fossil Gas', 'Fossil Hard coal']
    all_fossil = sum(genmix.values())
    all_fossil_co2 = sum(emission_factors[f] * genmix[f] for f in order) / 1000.0
    displaced_all = co2_displaced_reverse_merit_order(all_fossil + 1.0, genmix, emission_factors, order)
    np.testing.assert_allclose(displaced_all, all_fossil_co2)
    displaced_half = co2_displaced_reverse_merit_order(all_fossil / 2, genmix, emission_factors, order)
    assert np.all(displaced_half <= displaced_all)
    assert displaced_half.sum() < displaced_all.sum()
