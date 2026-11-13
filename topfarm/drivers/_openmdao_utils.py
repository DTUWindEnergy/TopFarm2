"""Exchange of design-variable values and bounds between TopFarm drivers and OpenMDAO.

TopFarm's drivers operate on a flat design vector in the driver-scaled space returned by
``Driver.get_design_var_values()``. Since OpenMDAO 3.44, scaling is handled by the driver's
autoscaler: the ``lower``/``upper``/``equals`` metadata of design variables and constraints are
in model space (``None`` when unbounded) and ``Driver._set_design_var`` expects model-space
values. These helpers route values and bounds through the autoscaler so that they stay in the
same space as the values the drivers work with.
"""
import numpy as np

# Stand-in for an unbounded side of a design variable; OpenMDAO used this finite value
# (INF_BOUND) before representing unbounded variables with None in 3.45.1.
_UNBOUNDED = 1.0e30


def _ordered_bounds(lower, upper, scaler):
    """Reverse scaled bounds elementwise where the scaler is negative.

    OpenMDAO preserves the model-space bound labels and infinity signs when scaling.
    A negative scaler reverses both the inequality direction and its unbounded side.
    """
    if scaler is None or not np.any(np.asarray(scaler) < 0):
        return lower, upper

    negative = np.asarray(scaler) < 0
    lower = -np.inf if lower is None else lower
    upper = np.inf if upper is None else upper
    ordered_lower = np.where(negative, np.where(np.isposinf(upper), -np.inf, upper), lower)
    ordered_upper = np.where(negative, np.where(np.isneginf(lower), np.inf, lower), upper)
    return (None if np.all(np.isneginf(ordered_lower)) else ordered_lower,
            None if np.all(np.isposinf(ordered_upper)) else ordered_upper)


def desvar_bounds(driver, name):
    """Return the (lower, upper) bounds of design variable ``name`` in driver-scaled space.

    Discrete bounds are already unscaled. Unbounded elements are returned as -/+1e30.
    """
    meta = driver._designvars[name]
    if meta['discrete']:
        lower, upper = meta['lower'], meta['upper']
    else:
        bounds = driver._autoscaler.get_bounds_scaling('design_var')[name]
        lower, upper = _ordered_bounds(bounds.lower, bounds.upper, meta['total_scaler'])
    lower = -_UNBOUNDED if lower is None else np.where(np.isneginf(lower), -_UNBOUNDED, lower)
    upper = _UNBOUNDED if upper is None else np.where(np.isposinf(upper), _UNBOUNDED, upper)
    return lower, upper


def constraint_bounds(driver, name):
    """Return the (lower, upper, equals) bounds of constraint ``name`` in driver-scaled space.

    Unused bounds are returned as None.
    """
    bounds = driver._autoscaler.get_bounds_scaling('constraint')[name]
    lower, upper = _ordered_bounds(bounds.lower, bounds.upper, driver._cons[name]['total_scaler'])
    return lower, upper, bounds.equals


def set_design_vars(driver, x, desvar_idx):
    """Write the flat driver-scaled design vector ``x`` into the model.

    ``desvar_idx`` maps each design variable name to its (start, end) slice of ``x``.
    Continuous design variables are unscaled by the driver's autoscaler, as OpenMDAO's own
    drivers do; discrete design variables are not scaled and are set directly.
    """
    dv_vec = driver._vectors['design_var']
    continuous = []
    for name, meta in driver._designvars.items():
        i, j = desvar_idx[name]
        if meta['discrete']:
            driver._set_design_var(name, x[i:j])
        else:
            if dv_vec is None:
                raise RuntimeError(f"{type(driver).__name__} has no design variable vector to set "
                                   f"'{name}' through; OpenMDAO could not create it for this model.")
            dv_vec[name] = np.asarray(x[i:j])
            continuous.append(name)
    if continuous:
        dv_vec.driver_scaling = True
        driver._set_design_vars(continuous, driver_scaling=True)
