"""PyWake objectives (AEP, NPV, IRR) and the names accepted for sites, turbines and wake models."""

import importlib
import threading

import numpy as np

from ..schema import Field, Issue, as_numbers

SITES = {
    "hornsrev1": "py_wake.examples.data.hornsrev1:Hornsrev1Site",
    "iea37": "py_wake.examples.data.iea37:IEA37Site",
    "lillgrund": "py_wake.examples.data.lillgrund:LillgrundSite",
}
WIND_TURBINES = {
    "v80": "py_wake.examples.data.hornsrev1:V80",
    "iea37": "py_wake.examples.data.iea37:IEA37_WindTurbines",
    "swt23": "py_wake.examples.data.lillgrund:SWT23",
    "dtu10mw": "py_wake.examples.data.dtu10mw:DTU10MW",
}
WAKE_MODELS = {
    "noj": "py_wake.deficit_models:NOJDeficit",
    "nojlocal": "py_wake.deficit_models:NOJLocalDeficit",
    "turbonoj": "py_wake.deficit_models:TurboNOJDeficit",
    "bastankhahgaussian": "py_wake.deficit_models:BastankhahGaussianDeficit",
    "iea37simplebastankhahgaussian": "py_wake.deficit_models:IEA37SimpleBastankhahGaussianDeficit",
    "niayifargaussian": "py_wake.deficit_models:NiayifarGaussianDeficit",
    "zonggaussian": "py_wake.deficit_models:ZongGaussianDeficit",
    "carbajofuertesgaussian": "py_wake.deficit_models:CarbajofuertesGaussianDeficit",
    "turbogaussian": "py_wake.deficit_models:TurboGaussianDeficit",
    "gcl": "py_wake.deficit_models:GCLDeficit",
    "fuga": "py_wake.deficit_models:FugaDeficit",
    "nowake": "py_wake.deficit_models:NoWakeDeficit",
}
TURBULENCE_MODELS = {
    "crespohernandez": "py_wake.turbulence_models:CrespoHernandez",
    "stf2005": "py_wake.turbulence_models:STF2005TurbulenceModel",
    "stf2017": "py_wake.turbulence_models:STF2017TurbulenceModel",
    "gcl": "py_wake.turbulence_models:GCLTurbulence",
}
DEFLECTION_MODELS = {
    "jimenez": "py_wake.deflection_models:JimenezWakeDeflection",
    "gclhill": "py_wake.deflection_models:GCLHillDeflection",
}
# These wake models read the local turbulence, so PyWake needs a turbulence model for them
# (check_wind_inputs asks the model itself; this list is for the help text).
NEEDS_TURBULENCE = ("nojlocal", "niayifargaussian", "zonggaussian", "carbajofuertesgaussian")

# PyWake switches its numpy backend for the whole process while it differentiates, so two
# threads must not call PyWake at the same time (studies with workers > 1).
PYWAKE_LOCK = threading.Lock()

# Design variable name -> PyWake keyword.
PYWAKE_INPUTS = {"x": "x", "y": "y", "z": "h", "type": "type", "yaw": "yaw"}

WIND_FIELDS = (
    Field("site", "name_or_object", "PyWake site: a name or a Site object.", choices=tuple(SITES)),
    Field("wind_turbines", "name_or_object", "PyWake wind turbines: a name or a WindTurbines object.",
          choices=tuple(WIND_TURBINES)),
    Field("wake_model", "name_or_object", "Wake deficit model: a name, class or instance.", default="noj",
          choices=tuple(WAKE_MODELS)),
    Field("wake_model_options", "dict", "Keyword arguments for the wake model class.", default={}),
    Field("turbulence_model", "name_or_object",
          f"Turbulence model; needed by {', '.join(NEEDS_TURBULENCE)}.", choices=tuple(TURBULENCE_MODELS)),
    Field("deflection_model", "name_or_object", "Wake deflection model, so that yaw steers the wakes.",
          choices=tuple(DEFLECTION_MODELS)),
    Field("shear_exponent", "number", "Power-law wind shear, e.g. 0.1, so that hub height (z) changes the wind "
          "speed. Needs a site name."),
    Field("shear_height", "positive", "Height in metres at which the site's wind speeds apply.", default=100.0),
    Field("types", "numbers", "Turbine type of each turbine when type is not a design variable, e.g. to compare "
          "type layouts in a study."),
    Field("wind_farm_model", "object", "A ready PyWake wind-farm model. Replaces site, wind_turbines, wake_model, "
          "turbulence_model, deflection_model and shear_exponent."),
    Field("wd", "numbers", "Wind directions in degrees. Default: the site's."),
    Field("ws", "numbers", "Wind speeds in m/s. Default: the site's."),
    Field("gradients", "choice", "How gradient-based optimizers get the derivatives: 'exact' from PyWake's "
          "automatic differentiation (much faster), or 'finite_difference'.", default="exact",
          choices=("exact", "finite_difference")),
    Field("fixed_turbines", "dict", "Turbines that never move but whose wakes count, e.g. a neighbouring farm: "
          "{'x': [...], 'y': [...]} and optionally 'type'. Only your own turbines' AEP is counted. "
          "Needs gradients='finite_difference'."),
    Field("n_cpu", "count", "CPUs PyWake may use for each evaluation.", default=1),
)
# PyWake's exact gradients are NaN for GCL and do not match finite differences for Fuga's
# lookup tables (checked for GCLDeficit and FugaDeficit; the other Fuga models use the same tables).
NO_EXACT_GRADIENTS = ("GCLDeficit", "Fuga")
_SHARED_FINANCE = (
    Field("energy_price", "positive", "Income per GWh produced, e.g. 60000 for 60 EUR/MWh.", required=True),
    Field("capex", "number", "Investment paid at the start.", required=True),
    Field("opex_per_year", "number_or_numbers", "Yearly operating cost: one number, or one per year.",
          default=0.0),
    Field("lifetime", "count", "Project lifetime in years.", required=True),
)
NPV_FIELDS = WIND_FIELDS + _SHARED_FINANCE + (
    Field("discount_rate", "number", "Yearly discount rate, e.g. 0.05.", required=True),
)
IRR_FIELDS = WIND_FIELDS + _SHARED_FINANCE


def load(path):
    module_name, class_name = path.split(":")
    return getattr(importlib.import_module(module_name), class_name)


def make(table, value, options=None):
    """Turn a table name, a class or an instance into an instance."""
    if isinstance(value, str):
        value = load(table[value])
    if isinstance(value, type):
        return value(**(options or {}))
    return value


def check_wind_inputs(model, design):
    issues = []
    if model["wind_farm_model"] is not None:
        for key in ("site", "wind_turbines", "turbulence_model", "deflection_model", "shear_exponent"):
            if model[key] is not None:
                issues.append(Issue(f"model.{key}", "cannot be combined with model.wind_farm_model.",
                                    "Remove one of them."))
        if model["wake_model"] != "noj" or model["wake_model_options"]:
            issues.append(Issue("model.wake_model", "is not used with model.wind_farm_model, which has its own.",
                                "Remove wake_model and wake_model_options."))
        deficit = getattr(model["wind_farm_model"], "wake_deficitModel", None)
    else:
        for key in ("site", "wind_turbines"):
            if model[key] is None:
                issues.append(Issue(f"model.{key}", "is required.", "Give a name or a PyWake object."))
        if model["wake_model_options"] and not isinstance(model["wake_model"], (str, type)):
            issues.append(Issue("model.wake_model_options", "only applies when wake_model is a name or a class.",
                                "Remove the options or pass a class."))
            return issues
        try:
            deficit = make(WAKE_MODELS, model["wake_model"], model["wake_model_options"])
        except (TypeError, ValueError) as exc:
            issues.append(Issue("model.wake_model_options", f"the wake model rejects them: {exc}",
                                "Check the option names of the wake model class."))
            return issues
        # PyWake deficits that read the local (effective) turbulence say so in TI_key.
        if getattr(deficit, "TI_key", "") == "TI_eff_ilk" and model["turbulence_model"] is None:
            issues.append(Issue("model.turbulence_model", f"is required by wake model {model['wake_model']!r}.",
                                "Set it to e.g. 'crespohernandez'."))
        if model["shear_exponent"] is not None and not isinstance(model["site"], str):
            issues.append(Issue("model.shear_exponent", "needs a site name.", "Give your Site object its own shear."))
        if "yaw" in design and model["deflection_model"] is None:
            issues.append(Issue("model.deflection_model", "is not set, so yaw only lowers the yawed turbines' "
                                "power and never steers a wake.", "Set it to e.g. 'jimenez'.", "warning"))
        if "z" in design and model["shear_exponent"] is None:
            issues.append(Issue("model.shear_exponent", "is not set, so hub height (z) does not change the wind "
                                "speed.", "Set it to e.g. 0.1.", "warning"))
    if model["types"] is not None:
        types = np.asarray(model["types"], dtype=float)
        if "type" in design or len(types) != len(design["x"]["initial"]) or np.any(types % 1 != 0) or np.any(types < 0):
            issues.append(Issue("model.types", "needs one turbine type index per turbine, and no type design "
                                "variable.", "e.g. [0, 1, 0], or remove design_variables.type."))
    if model["gradients"] == "exact" and type(deficit).__name__.startswith(NO_EXACT_GRADIENTS):
        issues.append(Issue("model.gradients", f"cannot be 'exact' with {type(deficit).__name__}: PyWake's exact "
                            "gradients are wrong for it.", "Set model.gradients to 'finite_difference'."))
    if model["fixed_turbines"] is not None:
        issues += check_fixed_turbines(model, design)
    return issues


def check_fixed_turbines(model, design):
    path, fixed = "model.fixed_turbines", model["fixed_turbines"]
    issues = [Issue(f"{path}.{key}", "unknown key.", "Use x, y and optionally type.")
              for key in fixed if key not in ("x", "y", "type")]
    lengths = {key: len(as_numbers(fixed[key])) for key in ("x", "y", "type")
               if key in fixed and as_numbers(fixed[key]) is not None}
    if "x" not in lengths or "y" not in lengths or len(set(lengths.values())) != 1:
        issues.append(Issue(path, "needs x and y (and type, if given) as lists of the same length.",
                            "e.g. {'x': [2000, 2500], 'y': [0, 0]}"))
    types = as_numbers(fixed.get("type", [0]))
    if types is None or np.any(types != np.round(types)) or np.any(types < 0):
        issues.append(Issue(f"{path}.type", "must be a list of turbine type indices.", "e.g. [0, 1]"))
    for variable in ("z", "yaw"):
        if variable in design:
            issues.append(Issue(path, f"cannot be combined with the {variable} design variable.",
                                f"Remove design_variables.{variable} or the fixed turbines."))
    if model["gradients"] == "exact":
        # PyWake's exact gradients are of all turbines' AEP; here only your own turbines count.
        issues.append(Issue("model.gradients", "cannot be 'exact' with fixed_turbines.",
                            "Set model.gradients to 'finite_difference'."))
    return issues


def check_finance_inputs(model, design):
    issues = check_wind_inputs(model, design)
    if model.get("discount_rate") is not None and model["discount_rate"] <= -1:
        issues.append(Issue("model.discount_rate", "must be above -1.", "Use a yearly rate such as 0.05."))
    opex = model["opex_per_year"]
    lifetime = model["lifetime"]
    if as_numbers(opex) is not None and len(opex) != lifetime:
        issues.append(Issue("model.opex_per_year", f"has {len(opex)} values but lifetime is {lifetime}.",
                            "Give one value per year, or a single number."))
    return issues


def wind_farm_model(model):
    if model["wind_farm_model"] is not None:
        return model["wind_farm_model"]
    from py_wake.site.shear import PowerShear
    from py_wake.wind_farm_models import PropagateDownwind

    turbulence, deflection, alpha = model["turbulence_model"], model["deflection_model"], model["shear_exponent"]
    shear = None if alpha is None else {"shear": PowerShear(model["shear_height"], alpha)}
    return PropagateDownwind(
        make(SITES, model["site"], shear),
        make(WIND_TURBINES, model["wind_turbines"]),
        wake_deficitModel=make(WAKE_MODELS, model["wake_model"], model["wake_model_options"]),
        turbulenceModel=None if turbulence is None else make(TURBULENCE_MODELS, turbulence),
        deflectionModel=None if deflection is None else make(DEFLECTION_MODELS, deflection),
    )


def aep_functions(model):
    """Return aep(x, y, **others) -> AEP in GWh, and aep_gradients with the same arguments.

    aep_gradients returns d(AEP)/d(input) for each input in call order, as (1, n_wt) arrays;
    None for `type`, which is an integer and has no gradient.
    """
    from py_wake.utils.gradients import autograd

    wfm = wind_farm_model(model)

    def pywake_keywords(others):
        keywords = {PYWAKE_INPUTS[name]: value for name, value in others.items()}
        if model["types"] is not None:
            keywords["type"] = model["types"]
        if "type" in keywords:
            keywords["type"] = np.round(keywords["type"]).astype(int)
        if "yaw" in keywords:
            keywords["tilt"] = 0
        return keywords

    def aep(x, y, **others):
        keywords = pywake_keywords(others)
        fixed, n_wt = model["fixed_turbines"], len(x)
        if fixed is None:
            with PYWAKE_LOCK:
                return float(wfm(x, y, wd=model["wd"], ws=model["ws"], n_cpu=model["n_cpu"], **keywords).aep().sum())
        x, y = np.concatenate([x, fixed["x"]]), np.concatenate([y, fixed["y"]])
        if "type" in keywords or "type" in fixed:
            fixed_type = np.asarray(fixed.get("type", np.zeros(len(fixed["x"]))), dtype=int)
            keywords["type"] = np.concatenate([keywords.get("type", np.zeros(n_wt, dtype=int)), fixed_type])
        with PYWAKE_LOCK:
            result = wfm(x, y, wd=model["wd"], ws=model["ws"], n_cpu=model["n_cpu"], **keywords)
            return float(result.aep().sum(["wd", "ws"]).values[:n_wt].sum())  # only your own turbines

    def aep_gradients(x, y, **others):
        names = ["x", "y", *others]
        wrt = [PYWAKE_INPUTS[name] for name in names if name != "type"]
        with PYWAKE_LOCK:
            gradients = iter(wfm.aep_gradients(gradient_method=autograd, wrt_arg=wrt, x=x, y=y, wd=model["wd"],
                                               ws=model["ws"], n_cpu=model["n_cpu"], **pywake_keywords(others)))
        return [None if name == "type" else np.atleast_2d(next(gradients)) for name in names]

    return aep, aep_gradients


def _cash_flows(aep, model):
    years = np.arange(1, model["lifetime"] + 1)
    return years, aep * model["energy_price"] - np.broadcast_to(model["opex_per_year"], years.shape)


def npv(aep, model):
    years, yearly = _cash_flows(aep, model)
    return float(np.sum(yearly / (1 + model["discount_rate"]) ** years) - model["capex"])


def npv_per_aep(model):
    """d(NPV)/d(AEP): every year's extra income, discounted."""
    years = np.arange(1, model["lifetime"] + 1)
    return model["energy_price"] * np.sum((1.0 + model["discount_rate"]) ** -years)


def irr(aep, model):
    import numpy_financial

    _, yearly = _cash_flows(aep, model)
    value = numpy_financial.irr(np.concatenate([[-model["capex"]], yearly]))
    if not np.isfinite(value):
        raise ValueError("IRR is undefined here: the yearly income never repays capex. "
                         "Check energy_price, capex and opex_per_year.")
    return float(value)


def irr_per_aep(aep, rate, model):
    """d(IRR)/d(AEP), from differentiating sum(cash flow / (1 + IRR) ** year) = capex."""
    years, yearly = _cash_flows(aep, model)
    d_by_aep = model["energy_price"] * np.sum((1.0 + rate) ** -years)
    d_by_rate = np.sum(-years * yearly * (1.0 + rate) ** -(years + 1))
    return -d_by_aep / d_by_rate


def _component(value_function, gradient_function, output, unit, design, n_wt, model):
    from topfarm.cost_models.cost_model_wrappers import CostModelComponent

    input_keys = [name for name in design if name in PYWAKE_INPUTS]
    exact = model["gradients"] == "exact"
    # use_constraint_violation=False: otherwise CostModelComponent skips strongly infeasible layouts
    # and keeps the previous outputs, so the reported objective would belong to another layout.
    return CostModelComponent(input_keys=input_keys, n_wt=n_wt, cost_function=value_function,
                              cost_gradient_function=gradient_function if exact else None,
                              output_keys=[(output, 0.0)], output_unit=unit, maximize=True,
                              use_constraint_violation=False)


def _scaled(gradients, factor):
    return [None if gradient is None else factor * gradient for gradient in gradients]


def build_aep(model, design, n_wt):
    aep, aep_gradients = aep_functions(model)
    return _component(aep, aep_gradients, "AEP", "GWh", design, n_wt, model)


def build_npv(model, design, n_wt):
    aep, aep_gradients = aep_functions(model)

    def value(**inputs):
        return npv(aep(**inputs), model)

    def gradients(**inputs):
        return _scaled(aep_gradients(**inputs), npv_per_aep(model))

    return _component(value, gradients, "NPV", "", design, n_wt, model)


def build_irr(model, design, n_wt):
    aep, aep_gradients = aep_functions(model)

    def value(**inputs):
        return irr(aep(**inputs), model)

    def gradients(**inputs):
        energy = aep(**inputs)
        return _scaled(aep_gradients(**inputs), irr_per_aep(energy, irr(energy, model), model))

    return _component(value, gradients, "IRR", "", design, n_wt, model)
