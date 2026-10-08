"""Reporting helpers for combining LCA / O&M / displacement CO2 figures.

"""


def carbon_intensity(lca_co2, om_co2_lifetime, co2_displaced, aep_gwh_per_year, lifetime_years):
    """Lifecycle carbon intensity of the wind farm's electricity production.

    Parameters
    ----------
    lca_co2 : float
        Manufacturing-phase CO2 [t CO2e], e.g. from ``LCACostModelComponent``
    om_co2_lifetime : float
        O&M vessel CO2 over the plant lifetime [t CO2e], e.g. from ``OMCO2CostModelComponent``
    co2_displaced : float
        CO2 displaced over the plant lifetime [t CO2e], e.g. from ``CO2DisplacementComponent``
    aep_gwh_per_year : float
        Annual energy production [GWh/year]
    lifetime_years : float
        Plant lifetime [years]

    Returns
    -------
    float
        Carbon intensity [g CO2 / kWh]. Negative values mean the farm's production displaces
        more fossil CO2 than its own manufacturing and O&M emit.
    """
    net_co2_tonnes = lca_co2 + om_co2_lifetime - co2_displaced
    lifetime_generation_kwh = aep_gwh_per_year * 1e6 * lifetime_years
    return net_co2_tonnes * 1e6 / lifetime_generation_kwh


def carbon_payback_years(lca_co2, om_co2_annual, aep_gwh_per_year, grid_emission_factor_g_per_kwh):
    """Embodied-carbon payback time: how many years of operation it takes for the CO2
    displaced by the wind farm's production to offset its one-off manufacturing CO2 (net of
    the ongoing O&M CO2 rate) - the standard "carbon payback time" concept in wind energy LCA.

    Parameters
    ----------
    lca_co2 : float
        Manufacturing-phase CO2 [t CO2e], e.g. from ``LCACostModelComponent``
    om_co2_annual : float
        Annual O&M vessel CO2 [t CO2e/year], e.g. from ``OMCO2CostModelComponent``'s
        ``om_co2_annual`` additional output
    aep_gwh_per_year : float
        Annual energy production [GWh/year]
    grid_emission_factor_g_per_kwh : float
        Average or marginal grid emission factor [g CO2 / kWh]

    Returns
    -------
    float
        Payback time [years]. Can be negative or infinite if the annual O&M CO2 alone already
        exceeds the annual CO2 displaced (the farm would then never "pay back" its footprint).
    """
    co2_displaced_per_year = aep_gwh_per_year * grid_emission_factor_g_per_kwh
    net_annual_avoided = co2_displaced_per_year - om_co2_annual
    return lca_co2 / net_annual_avoided
