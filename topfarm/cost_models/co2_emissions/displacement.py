"""CO2 displaced by renewable generation substituting fossil-fuel-based generation.

Two methods:

- ``co2_displaced``: linear marginal displacement factor (MDF) method, per Kainz et al. (2025),
  "An initial study on the environmental value of wind farm control", J. Phys.: Conf. Ser. 3131
  012044, doi:10.1088/1742-6596/3131/1/012044. Assumes the plant is a small perturbation on the
  grid, so the displacement factor is independent of the plant's own output. Takes a single
  annual power/factor pair, or matching hourly time series - ``sum(power * factor)`` handles
  both.
- ``co2_displaced_reverse_merit_order``: nonlinear, self-saturating method per Peterson, L. E.
  (2024), "Multi-objective optimization for hybrid sizing and objective function development",
  https://findit.dtu.dk/en/catalog/670b0fca526c6d43d949434b. Uses an hourly per-fuel
  generation-mix series and a merit order to cap displacement once the plant's own output
  exceeds the fossil generation still running that hour.
"""
import numpy as np

from topfarm.cost_models.cost_model_wrappers import CostModelComponent


def co2_displaced(power_gwh, displacement_factor_g_per_kwh, lifetime_years=1):
    """CO2 displaced by producing ``power_gwh`` of renewable energy.

    ``sum(power * displacement_factor) * lifetime_years``, in t CO2e (GWh x g/kWh gives
    tonnes directly). ``power_gwh`` and ``displacement_factor_g_per_kwh`` may be scalars (a
    single annual total and factor) or matching arrays (e.g. an hourly power time series and
    hourly marginal displacement factor - g/kWh is numerically the same as kg/MWh).

    Parameters
    ----------
    power_gwh : float or array_like
        Energy produced [GWh]
    displacement_factor_g_per_kwh : float or array_like
        Average or marginal grid displacement factor [g CO2 / kWh]
    lifetime_years : float
        Number of years (or repeats of the time series) to account for

    Returns
    -------
    float
        CO2 displaced [t CO2e]
    """
    power_gwh = np.asarray(power_gwh)
    displacement_factor_g_per_kwh = np.asarray(displacement_factor_g_per_kwh)
    return float(np.sum(power_gwh * displacement_factor_g_per_kwh) * lifetime_years)


class CO2DisplacementComponent(CostModelComponent):
    """CO2 displaced by the wind farm's energy production (see ``co2_displaced``).

    ``displacement_factor`` is a single average/marginal factor for the constant-factor
    method (default ``power_key='aep'``), or an hourly time series paired with an hourly
    power time series (``power_key='power_t'``, in GWh) for the linear MDF method.
    """

    def __init__(self, n_wt, displacement_factor, power_key='aep', lifetime_years=25, **kwargs):
        """
        Parameters
        ----------
        n_wt : int
            Number of turbines
        displacement_factor : float or array_like
            Displacement factor [g CO2 / kWh], matching ``power_key``'s input (scalar or array)
        power_key : str
            Name of the power input: ``'aep'`` (scalar, [GWh/year]) or ``'power_t'`` (array,
            [GWh] per timestep)
        lifetime_years : float
            Plant lifetime [years]
        """
        power_default = 0.0 if np.ndim(displacement_factor) == 0 else np.zeros(len(displacement_factor))

        def displacement_cost_function(**kw):
            annual = co2_displaced(kw[power_key], displacement_factor)
            return annual * lifetime_years, {'co2_displaced_annual': annual}

        CostModelComponent.__init__(
            self,
            input_keys=[(power_key, power_default)],
            n_wt=n_wt,
            cost_function=displacement_cost_function,
            additional_output=[('co2_displaced_annual', 0.0)],
            output_keys=[('co2_displaced', 0.0)],
            objective=False,
            output_unit='t',
            **kwargs,
        )


def co2_displaced_reverse_merit_order(power_t_mwh, genmix, emission_factors, displacement_order):
    """CO2 displaced by a power time series, using the reverse-merit-order method.

    For each timestep, walks ``displacement_order`` (most expensive/last-dispatched fuel
    first) and works out how much of that fuel's actual running generation is displaced by the
    plant's own output, before moving on to the next fuel type for any remaining output. Caps
    out once the plant's own output exceeds all the fossil generation running that hour.

    Parameters
    ----------
    power_t_mwh : array_like
        Plant power output per timestep [MWh], length T
    genmix : dict of str : array_like
        Hourly generation [MWh] for each fuel type in ``displacement_order``, each of length T
    emission_factors : dict of str : float
        Emission factor [kg CO2eq / MWh] for each fuel type in ``displacement_order``
    displacement_order : list of str
        Fuel type keys (into ``genmix``/``emission_factors``), most expensive/last-dispatched
        (i.e. first to be displaced by added wind generation) first

    Returns
    -------
    ndarray
        CO2 displaced at each timestep [t CO2e], length T - sum for the total over the period
    """
    power_t_mwh = np.asarray(power_t_mwh, dtype=float)
    displaced_t = np.zeros_like(power_t_mwh)
    cumulative_mwh = np.zeros_like(power_t_mwh)
    for fuel in displacement_order:
        fuel_gen_t = np.asarray(genmix[fuel], dtype=float)
        remaining_capacity_t = power_t_mwh - cumulative_mwh
        displaced_this_fuel_t = np.clip(np.minimum(fuel_gen_t, remaining_capacity_t), 0.0, None)
        displaced_t += emission_factors[fuel] * displaced_this_fuel_t
        cumulative_mwh += fuel_gen_t
    return displaced_t / 1000.0  # kg -> t CO2e, per timestep


class CO2DisplacementMeritOrderComponent(CostModelComponent):
    """Time-series CO2 displacement using the reverse-merit-order method (see
    ``co2_displaced_reverse_merit_order``). Drop-in alternative to ``CO2DisplacementComponent``
    with the same ``co2_displaced`` output, for use when an hourly power time series and a
    matching per-fuel generation-mix time series are available."""

    def __init__(self, n_wt, genmix, emission_factors, displacement_order, lifetime_years=25,
                 **kwargs):
        """
        Parameters
        ----------
        n_wt : int
            Number of turbines
        genmix : dict of str : array_like
            Hourly generation [MWh] for each fuel type in ``displacement_order``
        emission_factors : dict of str : float
            Emission factor [kg CO2eq / MWh] for each fuel type in ``displacement_order``
        displacement_order : list of str
            Fuel type keys, most expensive/last-dispatched first
        lifetime_years : float
            Plant lifetime [years]
        """
        n_t = len(next(iter(genmix.values())))

        def displacement_cost_function(power_t, **kw):
            displaced_t = co2_displaced_reverse_merit_order(power_t, genmix, emission_factors,
                                                            displacement_order)
            annual = float(displaced_t.sum())
            return annual * lifetime_years, {'co2_displaced_annual': annual}

        CostModelComponent.__init__(
            self,
            input_keys=[('power_t', np.zeros(n_t))],
            n_wt=n_wt,
            cost_function=displacement_cost_function,
            additional_output=[('co2_displaced_annual', 0.0)],
            output_keys=[('co2_displaced', 0.0)],
            objective=False,
            output_unit='t',
            **kwargs,
        )
