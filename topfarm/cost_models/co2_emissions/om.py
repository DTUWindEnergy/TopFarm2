"""Operations & maintenance (O&M) vessel CO2 - a fast, layout-dependent analytic proxy.

- The per-engine-leg fuel-based CO2 formula (``vessel_leg_co2``, fuel = duration x power x
  SFOC, CO2 = fuel x EF_co2), per Festa, A., "Modeling and optimizing GHG emission reduction
  during the O&M phases of floating offshore wind farms", 2024.
- The maintenance-event structure (``MAINTENANCE_CATEGORIES``) reuses the six Carroll et al.
  offshore failure-rate categories, per Jakobsen, F. R., "Optimal offshore wind turbine sizing
  using LCoE with focus on operation and maintenance costs, wake effects, and cable
  infrastructure of Energiø Bornholm", 2026.

Each category occurs at a fixed annual rate per turbine and requires either a small crew
transfer vessel (CTV) or, for major component replacements, a heavy-lift wind turbine vessel
(WTV). Each event burns fuel during the round-trip transit to port and while working on site
(extended by a delay factor for mobilization/weather waiting), so total O&M CO2 responds to a
turbine's distance to port.
"""
import numpy as np

from topfarm.cost_models.cost_model_wrappers import CostModelComponent

# Six Carroll et al. failure-rate categories
MAINTENANCE_CATEGORIES = {
    'preventive': dict(rate_per_year=1.0, repair_h=50.0, vessel='CTV', delay_factor=1.5),
    'remote_reset': dict(rate_per_year=10.0, repair_h=2.0, vessel=None, delay_factor=1.0),
    'manual_reset': dict(rate_per_year=2.0, repair_h=3.0, vessel='CTV', delay_factor=1.5),
    'minor_repair': dict(rate_per_year=3.0, repair_h=7.5, vessel='CTV', delay_factor=2.0),
    'major_repair': dict(rate_per_year=0.3, repair_h=22.0, vessel='CTV', delay_factor=3.0),
    'major_replacement': dict(rate_per_year=0.11, repair_h=34.0, vessel='WTV', delay_factor=6.0),
}

# Illustrative, order-of-magnitude vessel parameters (not a calibrated fleet). CTV: small,
# fast crew-transfer vessel. WTV: large, slow heavy-lift jack-up vessel.
DEFAULT_VESSEL_PARAMS = {
    'CTV': dict(transit_speed_kmh=35.0, transit_power_kw=1000.0, onsite_power_kw=200.0,
                sfoc=200.0, ef_co2=3.17),
    'WTV': dict(transit_speed_kmh=20.0, transit_power_kw=6000.0, onsite_power_kw=3000.0,
                sfoc=200.0, ef_co2=3.17),
}


def vessel_leg_co2(duration_h, power_kw, sfoc=200.0, ef_co2=3.17):
    """CO2 from one vessel engine operating for ``duration_h`` at ``power_kw``.

    Standard IMO fuel-based method (fuel = duration x power x SFOC; CO2 = fuel x EF_co2)

    Parameters
    ----------
    duration_h : float
        Duration the engine runs [h]
    power_kw : float
        Engine power [kW]
    sfoc : float
        Specific fuel oil consumption [g fuel / kWh]
    ef_co2 : float
        CO2 emission factor [g CO2 / g fuel] (~3.17 for marine diesel/gas oil)

    Returns
    -------
    float
        CO2 [t CO2e]
    """
    fuel_g = duration_h * power_kw * sfoc
    return fuel_g * ef_co2 * 1e-6


def event_co2(category, distance_to_port_km, categories=None, vessel_params=None):
    """CO2 for a single maintenance event of the given category.

    Round-trip transit to port plus on-site time

    Parameters
    ----------
    category : str
        Key into ``categories``
    distance_to_port_km : float
        Distance from the turbine to port [km]
    categories : dict, optional
        Defaults to ``MAINTENANCE_CATEGORIES``
    vessel_params : dict, optional
        Defaults to ``DEFAULT_VESSEL_PARAMS``

    Returns
    -------
    float
        CO2 for one event [t CO2e]
    """
    categories = categories or MAINTENANCE_CATEGORIES
    vessel_params = vessel_params or DEFAULT_VESSEL_PARAMS
    params = categories[category]
    if params['vessel'] is None:
        return 0.0
    v = vessel_params[params['vessel']]

    transit_time_h = 2.0 * distance_to_port_km / v['transit_speed_kmh']
    onsite_time_h = params['repair_h'] * params['delay_factor']

    cruise_co2 = vessel_leg_co2(transit_time_h, v['transit_power_kw'], v['sfoc'], v['ef_co2'])
    onsite_co2 = vessel_leg_co2(onsite_time_h, v['onsite_power_kw'], v['sfoc'], v['ef_co2'])
    return cruise_co2 + onsite_co2


def om_co2_per_year(distance_to_port_km, n_wt, categories=None, vessel_params=None):
    """Annual O&M vessel CO2 for a wind farm of ``n_wt`` turbines at a given (mean) distance
    to port, summed over all maintenance categories.

    Parameters
    ----------
    distance_to_port_km : float or array_like
        Distance(s) from turbine(s) to port [km]. If array-like, the per-turbine event CO2
        is summed.
    n_wt : int
        Number of turbines represented by ``distance_to_port_km`` (1 if a single distance)
    categories : dict, optional
        Defaults to ``MAINTENANCE_CATEGORIES``
    vessel_params : dict, optional
        Defaults to ``DEFAULT_VESSEL_PARAMS``

    Returns
    -------
    float
        Annual O&M CO2 [t CO2e / year]
    """
    categories = categories or MAINTENANCE_CATEGORIES
    vessel_params = vessel_params or DEFAULT_VESSEL_PARAMS
    distances = np.atleast_1d(distance_to_port_km).astype(float)

    total = 0.0
    for name, params in categories.items():
        events_co2 = np.array([event_co2(name, d, categories, vessel_params) for d in distances])
        total += params['rate_per_year'] * events_co2.sum() * (n_wt / len(distances))
    return float(total)


class OMCO2CostModelComponent(CostModelComponent):
    """Layout-dependent O&M vessel CO2 estimate.

    Computes each turbine's distance to a fixed port location and aggregates the annual O&M
    vessel CO2 (``om_co2_per_year``) over the farm lifetime. Turbines placed closer to port
    reduce this term.
    """

    def __init__(self, n_wt, port_xy, lifetime_years=25, categories=None, vessel_params=None,
                 **kwargs):
        """
        Parameters
        ----------
        n_wt : int
            Number of turbines
        port_xy : tuple of float
            Fixed (x, y) port location, same units as the turbine positions
        lifetime_years : float
            Plant lifetime [years]
        categories : dict, optional
            Defaults to ``MAINTENANCE_CATEGORIES``
        vessel_params : dict, optional
            Defaults to ``DEFAULT_VESSEL_PARAMS``
        """
        self.port_xy = port_xy

        def om_cost_function(x, y, **kw):
            distances_km = np.hypot(np.asarray(x) - port_xy[0], np.asarray(y) - port_xy[1]) / 1000.0
            annual = om_co2_per_year(distances_km, n_wt, categories, vessel_params)
            lifetime = annual * lifetime_years
            return lifetime, {'om_co2_annual': annual}

        CostModelComponent.__init__(
            self,
            input_keys=['x', 'y'],
            n_wt=n_wt,
            cost_function=om_cost_function,
            additional_output=[('om_co2_annual', 0.0)],
            output_keys=[('om_co2_lifetime', 0.0)],
            objective=False,
            output_unit='t',
            **kwargs,
        )
