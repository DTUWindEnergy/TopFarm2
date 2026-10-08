"""Simplified LCA (life cycle assessment) engineering model: manufacturing-phase
(cradle-to-gate) CO2 for turbines and inter-array cables.

This is a fast mass x material-carbon-intensity-factor approximation meant for use inside a
layout-optimization loop, not a full ISO 14040/14044 LCA study - it covers a single impact
category (CO2e) and the manufacturing phase only (no use-phase, end-of-life, transport or
installation emissions).

Two independent ways to estimate turbine manufacturing CO2 are provided:

- ``turbine_manufacturing_co2_innwind`` (the default): a lightweight, numpy-only mass model
  (tower / nacelle-drivetrain / blades / hub+pitch) with material-level carbon-intensity
  factors. Based on:
  https://www.innwind.eu/-/media/sites/innwind/publications/deliverables/deliverabled1-23-final_innwind-eu.pdf
  as implemented in Excel:
  https://backend.orbit.dtu.dk/ws/portalfiles/portal/238100093/INNWIND2EICscalingModel_10Dec2020_Abrahamsen.xls

- ``turbine_manufacturing_co2_dtu``: a detailed alternative that reuses the bill-of-materials
  CO2 estimate already built into the DTU ``costmodels`` package, which sums
  ~24 turbine-component masses times individual material emission factors.

Cable manufacturing CO2 is a simple length-based factor, applied to the cable network length
computed by e.g. ``topfarm.cost_models.electrical.optiwindnet_wrapper.WFNComponent``.
"""
import numpy as np

from topfarm.cost_models.cost_model_wrappers import CostModelComponent

# Material carbon-intensity factors [t CO2e / t material], from
# Søndergaard, F. R.; Bonde, C., "Influence of wind turbine size on Levelized Cost of Energy of the offshore wind farm Energy Island Bornholm" 2025
STEEL = 3.62
RESIN = 4.77
GLASS = 2.0
FOAM = 7.8
COPPER = 4.1
MAGNETS = 27.6

# Inter-array cable manufacturing CO2 factor [t CO2e / km], from
# Jørgensen, E. K. ; Jakobsen, F. R., "Influence of Global Warming Potential taxation on Lev-elized Cost of Energy and Life Cycle Assessment of Off-shore Wind Farms" 2024
CABLE = 42.6941


def turbine_component_masses(rated_power_kw, rotor_diameter_m):
    """INNWIND-based turbine component mass model.

    Parameters
    ----------
    rated_power_kw : float
        Turbine rated power [kW]
    rotor_diameter_m : float
        Rotor diameter [m]

    Returns
    -------
    dict of str : float
        Component masses [kg]: ``tower``, ``nacelle_drivetrain``, ``blades``, ``hub_pitch``
    """
    power_kW = rated_power_kw
    diameter = rotor_diameter_m

    tower_mass = (power_kW / 10000) ** (2.5 / 2) * 628500

    low_speed_shaft = (power_kW / 5000) ** (3 / 2) * 27210
    main_bearing = 0.0092 * (8 / 600 * diameter - 0.033) * (diameter ** 2.5) * 2
    mechanical_brake_couplings = (power_kW / 5000) ** (3 / 2) * 1000
    bed_plate = diameter ** 1.953 * 1.295
    hydraulic_cooling_system = 0.08 * power_kW
    nacelle_cover = 13000 * (power_kW / 5000) ** (2 / 2)
    yaw_system = diameter ** 3.314 * 0.0009 * 1.6
    omega = (0.0013 * power_kW + 76.904) / (diameter / 2)
    mu = 0.92
    tau = power_kW / (omega * mu)
    gearbox = 0.65 * 13.25 * tau
    generator = 0.35 * 13.25 * tau
    nacelle_drivetrain_mass = (gearbox + generator + low_speed_shaft + main_bearing +
                               mechanical_brake_couplings + bed_plate + hydraulic_cooling_system +
                               nacelle_cover + yaw_system)

    blades_mass = 3 * (power_kW / 10000) ** (3 / 2) * 41716

    hub_mass = (power_kW / 5000) ** (2.3 / 2) * 40000
    pitch_mass = (power_kW / 5000) ** (2.3 / 2) * 15000
    hub_pitch_mass = hub_mass + pitch_mass

    return {
        'tower': tower_mass,
        'nacelle_drivetrain': nacelle_drivetrain_mass,
        'blades': blades_mass,
        'hub_pitch': hub_pitch_mass,
    }


def turbine_manufacturing_co2_innwind(rated_power_kw, rotor_diameter_m, n_wt=1,
                                      emission_factors=None, **kwargs):
    """Default turbine manufacturing CO2 estimate: INNWIND mass model x material CO2 factors.

    Parameters
    ----------
    rated_power_kw : float
        Turbine rated power [kW]
    rotor_diameter_m : float
        Rotor diameter [m]
    n_wt : int
        Number of turbines
    emission_factors : dict, optional
        Override any of ``steel``, ``resin``, ``glass``, ``foam``, ``copper``, ``magnets``
        [t CO2e / t material]

    Returns
    -------
    float
        Manufacturing CO2 for all ``n_wt`` turbines [t CO2e]
    """
    ef = dict(steel=STEEL, resin=RESIN, glass=GLASS, foam=FOAM, copper=COPPER, magnets=MAGNETS)
    if emission_factors:
        ef.update(emission_factors)

    m = turbine_component_masses(rated_power_kw, rotor_diameter_m)
    nacelle_drivetrain, blades, hub_pitch = m['nacelle_drivetrain'], m['blades'], m['hub_pitch']

    steel_mass = m['tower'] + nacelle_drivetrain * 0.885 + hub_pitch * 0.97
    resin_mass = nacelle_drivetrain * 0.04 + blades * 0.265 + hub_pitch * 0.012
    glass_mass = nacelle_drivetrain * 0.04 + blades * 0.645 + hub_pitch * 0.012
    foam_mass = blades * 0.09
    copper_mass = nacelle_drivetrain * 0.03
    magnets_mass = nacelle_drivetrain * 0.005

    co2_per_turbine = (
        steel_mass / 1000 * ef['steel'] +
        resin_mass / 1000 * ef['resin'] +
        glass_mass / 1000 * ef['glass'] +
        foam_mass / 1000 * ef['foam'] +
        copper_mass / 1000 * ef['copper'] +
        magnets_mass / 1000 * ef['magnets']
    )
    return co2_per_turbine * n_wt


def turbine_manufacturing_co2_dtu(rated_power_kw, rotor_diameter_m, n_wt=1, hub_height_m=100.0,
                                  rotor_speed_rpm=9.0, water_depth_m=25.0, lifetime_years=25,
                                  capacity_factor=0.4, **kwargs):
    """Turbine manufacturing CO2 estimate using the DTU offshore cost model.

    Parameters
    ----------
    rated_power_kw : float
        Turbine rated power [kW]
    rotor_diameter_m : float
        Rotor diameter [m]
    n_wt : int
        Number of turbines
    hub_height_m : float
        Hub height [m]
    rotor_speed_rpm : float
        Rotor speed [rpm]
    water_depth_m : float
        Water depth [m] (only affects the foundation cost, not the CO2 estimate, but is a
        required input of the underlying cost model)
    lifetime_years : float
        Plant lifetime [years]
    capacity_factor : float
        Capacity factor, used by the underlying cost model if no AEP is supplied

    Returns
    -------
    float
        Manufacturing CO2 for all ``n_wt`` turbines [t CO2e]
    """
    from costmodels.models.dtu_offshore import DTUOffshoreCostModel

    cost_model = DTUOffshoreCostModel(
        rated_power=rated_power_kw / 1000.0,
        rotor_speed=rotor_speed_rpm,
        rotor_diameter=rotor_diameter_m,
        hub_height=hub_height_m,
        lifetime=lifetime_years,
        capacity_factor=capacity_factor,
        nwt=n_wt,
    )
    cost_model.run(water_depth=water_depth_m)
    co2_per_wt_kg = float(np.asarray(cost_model._details['co2_emission_per_wt']).reshape(-1)[0])
    return co2_per_wt_kg / 1000.0 * n_wt


def cable_manufacturing_co2(cable_length_m, emission_factor=CABLE):
    """Inter-array cable manufacturing CO2.

    Parameters
    ----------
    cable_length_m : float
        Total cable network length [m]
    emission_factor : float
        Cable manufacturing CO2 factor [t CO2e / km]

    Returns
    -------
    float
        Cable manufacturing CO2 [t CO2e]
    """
    return cable_length_m / 1000.0 * emission_factor


class LCACostModelComponent(CostModelComponent):
    """Simplified LCA engineering model: manufacturing-phase (cradle-to-gate) CO2 for turbines
    and inter-array cables (see the module docstring for its scope and limitations).

    Combines a turbine manufacturing CO2 estimate (default ``turbine_manufacturing_co2_innwind``,
    or ``turbine_manufacturing_co2_dtu``) with a cable manufacturing CO2 estimate from a cable
    network length (e.g. ``topfarm.cost_models.electrical.optiwindnet_wrapper.WFNComponent``'s
    ``network_length`` output).
    """

    def __init__(self, n_wt, rated_power_kw, rotor_diameter_m, turbine_co2_function=None,
                 turbine_co2_kwargs=None, cable_emission_factor=CABLE, **kwargs):
        """
        Parameters
        ----------
        n_wt : int
            Number of turbines
        rated_power_kw : float
            Turbine rated power [kW]
        rotor_diameter_m : float
            Rotor diameter [m]
        turbine_co2_function : callable, optional
            ``turbine_manufacturing_co2_innwind`` (default) or
            ``turbine_manufacturing_co2_dtu``, or a custom function with the same signature
        turbine_co2_kwargs : dict, optional
            Extra keyword arguments forwarded to ``turbine_co2_function`` (e.g.
            ``hub_height_m`` for the DTU variant)
        cable_emission_factor : float
            Cable manufacturing CO2 factor [t CO2e / km]
        """
        if turbine_co2_function is None:
            turbine_co2_function = turbine_manufacturing_co2_innwind
        self.turbine_co2_function = turbine_co2_function
        turbine_co2_kwargs = turbine_co2_kwargs or {}

        turbine_co2 = turbine_co2_function(rated_power_kw, rotor_diameter_m, n_wt=n_wt,
                                           **turbine_co2_kwargs)

        def lca_cost_function(network_length, **kw):
            cable_co2 = cable_manufacturing_co2(network_length, cable_emission_factor)
            lca_co2 = turbine_co2 + cable_co2
            return lca_co2, {'turbine_co2': turbine_co2, 'cable_co2': cable_co2}

        CostModelComponent.__init__(
            self,
            input_keys=[('network_length', 0.0)],
            n_wt=n_wt,
            cost_function=lca_cost_function,
            additional_output=[('turbine_co2', 0.0), ('cable_co2', 0.0)],
            output_keys=[('lca_co2', 0.0)],
            objective=False,
            output_unit='t',
            **kwargs,
        )
