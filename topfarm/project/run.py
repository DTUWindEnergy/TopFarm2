"""Evaluate and optimize a built TopFarmProblem, and report values with their natural sign.

TopFarm minimizes `cost`, so a maximized objective such as AEP is negated inside the
problem. Everything returned from here is turned back: AEP, NPV and IRR come out positive.
"""

import random
import threading
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .models import objective_direction, term_direction, terms
from .optimizers import OPTIMIZERS

# np.random and random are shared by the whole process, so runs that use them take turns.
# Re-entrant, so a progress callback or a cost function can start another run in the same thread.
SEED_LOCK = threading.RLock()
HOLDS = 1e-6  # a smaller violation is rounding, e.g. a turbine exactly on the boundary


@dataclass
class Result:
    """What an evaluation or optimization found, in natural sign."""

    value: float                 # the objective; for a weighted sum, the sum. NaN if none finished
    objectives: dict             # the value of each objective term
    state: dict                  # design variable name -> array, one value per turbine
    constraint_violation: float  # 0.0 when every constraint, load limit and epsilon bound holds
    seconds: float = 0.0
    history: list = None         # optimize(): one dict per model evaluation, with the keys above
    cancelled: bool = False
    timed_out: bool = False
    not_met: list = field(default_factory=list)  # one sentence per constraint, load limit or epsilon bound not met


def scalar(value):
    return float(np.asarray(value).reshape(-1)[0])


def readable(value):
    return f"{value:,.0f}" if abs(value) >= 1e5 else f"{value:.6g}"  # NPV in euros reads better as -7,904,889


def natural(cost, direction):
    return -cost if direction == "maximize" else cost


def read_result(problem, config, **extra):
    objective, model = config["objective"], config["model"]
    value = natural(scalar(problem["cost"]), objective_direction(objective, model))
    names = [term["name"] for term in terms(objective)]
    if len(names) == 1:
        objectives = {names[0]: value}
    else:
        # A multi-objective group names each term's subsystem after its objective.
        objectives = {name: natural(scalar(problem[f"cost_comp.{name}.cost"]), term_direction(name, model))
                      for name in names}
    violation, not_met = limit_violation(problem, config, objectives)
    state = {name: problem[name] for name in config["design_variables"]}
    return Result(value, objectives, state, violation, not_met=not_met, **extra)


def limit_violation(problem, config, objectives):
    """How far the constraints, aep_load limits and epsilon bounds are exceeded in total, and a
    sentence for each one that does not hold."""
    objective, model = config["objective"], config["model"]
    try:
        total = scalar(problem["constraint_violation"])  # spacing, boundary and capacity together
    except KeyError:
        total = 0.0
    if OPTIMIZERS[config["optimizer"]["name"]].constraints == "aggregated":
        total += scalar(problem["sgd_constraint"])  # sgd's combined spacing and boundary, uncounted above
    not_met = [f"the spacing, boundary or capacity constraints are violated by {total:.3g} "
               "(squared metres for spacing and the boundary)"] if total > HOLDS else []
    if objective == "aep_load":
        over = np.asarray(problem["loads"]) - np.asarray(model["max_loads"], dtype=float)
        excess = float(np.sum(np.maximum(over, 0.0)))
        total += excess
        if excess > HOLDS:
            not_met.append(f"the loads exceed max_loads by {excess:.3g} in total")
    if isinstance(objective, dict) and objective["method"] == "epsilon_constraint":
        for term in objective["terms"][1:]:
            name, value, bound = term["name"], objectives[term["name"]], term["epsilon"]
            floor = term_direction(name, model) == "maximize"
            shortfall = max(bound - value if floor else value - bound, 0.0)
            total += shortfall
            if shortfall > HOLDS * max(1.0, abs(bound)):  # optimizers meet a bound only to their own tolerance
                not_met.append(f"{name} is {readable(value)}, but its epsilon asks for "
                               f"{'at least' if floor else 'at most'} {readable(bound)}")
    return total, not_met


def fill_normalization_scales(problem, config):
    """For a normalized weighted sum, set each missing term scale to |term| at the initial layout.

    The scales go into config, so saved runs, warm starts and study cases all divide by the same
    numbers and their values stay comparable.
    """
    objective = config["objective"]
    if not (isinstance(objective, dict) and objective["method"] == "weighted_sum" and objective["normalize"]):
        return
    if all(term["scale"] is not None for term in objective["terms"]):
        return
    problem.evaluate()  # the initial layout; the term costs do not depend on the scales
    for term in objective["terms"]:
        if term["scale"] is None:
            term["scale"] = abs(scalar(problem[f"cost_comp.{term['name']}.cost"])) or 1.0
    problem.model.cost_comp.weighted_sum.scales = [term["scale"] for term in objective["terms"]]


def evaluate(problem, config, state=None):
    state = state or {}
    unknown = [name for name in state if name not in config["design_variables"]]
    if unknown:
        raise ValueError(f"evaluate() got {unknown}, which are not design variables of this project: "
                         f"{list(config['design_variables'])}.")
    start = time.perf_counter()
    problem.evaluate(state)
    return read_result(problem, config, seconds=time.perf_counter() - start)


def evaluate_gradients(problem, config):
    """Gradient of the objective with respect to x and y, at the current layout, in natural sign."""
    problem.evaluate()  # without a run first, OpenMDAO would linearize at its zero start values
    # "cost" is the objective itself; TopFarm's final_cost may include a constraint penalty.
    gradients = problem.compute_totals(["cost"], wrt=["x", "y"], return_format="dict")["cost"]
    sign = -1.0 if objective_direction(config["objective"], config["model"]) == "maximize" else 1.0
    return {name: sign * np.asarray(gradients[name]).reshape(-1) for name in ("x", "y")}


@contextmanager
def random_numbers(seed, draws_random_numbers):
    """Run with np.random and random seeded, and restore their state afterwards.

    Runs that draw random numbers hold SEED_LOCK even without a seed, so that they cannot
    consume the random stream of a seeded run in another thread.
    """
    if seed is None and not draws_random_numbers:
        yield
        return
    with SEED_LOCK:
        if seed is None:
            yield
            return
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed(int(seed))
            random.seed(int(seed))
            yield
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)


class StopRequested(Exception):
    """Raised inside a model evaluation to stop the optimizer."""


class RunHooks:
    """Check for a stop request and report progress at every model evaluation.

    Once a stop is requested, the first evaluation raises StopRequested. Some drivers catch
    it and carry on (scipy until its loop ends), so every later evaluation returns the last
    outputs again with zero gradients, which ends those loops fast.

    The hooks also keep the run's history. TopFarm's own recorder cannot be used for that: it
    keys outputs by their last name, so the `cost` of each multi-objective term mixes with the
    combined `cost`, and it goes on recording the frozen evaluations after a stop.
    """

    def __init__(self, problem, config, progress, should_stop):
        self.problem, self.config = problem, config
        self.progress, self.should_stop = progress, should_stop
        self.stopped = False
        self.last = None    # Result of the last evaluation that finished before the stop
        self.history = []   # one dict per finished evaluation
        self.patched = []   # (object, attribute name, its own previous value or None)

    def install(self):
        from openmdao.api import ExplicitComponent

        for component in self.problem.model.cost_comp.system_iter(include_self=True, typ=ExplicitComponent):
            self._guard(component)
        objective_comp = self.problem.model.objective_comp
        original = objective_comp.compute

        def compute_and_report(inputs, outputs, *args, **kwargs):
            original(inputs, outputs, *args, **kwargs)
            if not self.stopped:
                self.last = read_result(self.problem, self.config)
                self.history.append({"value": self.last.value, "objectives": self.last.objectives,
                                     "constraint_violation": self.last.constraint_violation,
                                     "state": self.last.state})
                if self.progress:
                    self.progress({"evaluation": len(self.history), "value": self.last.value,
                                   "state": self.last.state})

        self._patch(objective_comp, "compute", compute_and_report)

    def _guard(self, component):
        compute, compute_partials = component.compute, component.compute_partials
        saved = {}

        def guarded_compute(inputs, outputs, *args, **kwargs):
            if self.stopped:
                if "outputs" in saved:
                    outputs.set_val(saved["outputs"])
                return
            self._raise_if_stop_requested()
            compute(inputs, outputs, *args, **kwargs)
            saved["outputs"] = outputs.asarray(copy=True)

        def guarded_compute_partials(inputs, partials, *args, **kwargs):
            if self.stopped:
                for key in partials:
                    partials[key] = 0.0
                return
            self._raise_if_stop_requested()
            compute_partials(inputs, partials, *args, **kwargs)

        self._patch(component, "compute", guarded_compute)
        self._patch(component, "compute_partials", guarded_compute_partials)

    def _patch(self, target, name, replacement):
        self.patched.append((target, name, target.__dict__.get(name)))
        setattr(target, name, replacement)

    def _raise_if_stop_requested(self):
        if self.should_stop():
            self.stopped = True
            raise StopRequested()

    def remove(self):
        for target, name, previous in reversed(self.patched):
            if previous is None:
                del target.__dict__[name]  # the class method is used again
            else:
                target.__dict__[name] = previous


def stop_doe_on_request(driver, hooks):
    """Make a DOEDriver stop drawing samples after a stop request; returns the original generator.

    DOEDriver catches the exception of each failed case and goes on with the next sample, so
    without this a cancelled run would still go through every remaining sample.
    """
    from openmdao.api import DOEDriver
    from openmdao.drivers.doe_generators import DOEGenerator

    if not isinstance(driver, DOEDriver):
        return None
    original = driver.options["generator"]

    class StopOnRequest(DOEGenerator):
        def __call__(self, design_vars, model=None):
            for case in original(design_vars, model):
                if hooks.stopped:
                    return
                yield case

    driver.options["generator"] = StopOnRequest()
    return original


def optimize(problem, config, progress=None, cancel_event=None, timeout=None):
    """Run the optimizer from the config's initial layout. progress(dict) is called after each
    model evaluation; setting cancel_event, or passing timeout seconds, stops the run early."""
    initial = {name: np.asarray(spec["initial"], dtype=float) for name, spec in config["design_variables"].items()}
    timed_out = threading.Event()

    def should_stop():
        return timed_out.is_set() or (cancel_event is not None and cancel_event.is_set())

    hooks = RunHooks(problem, config, progress, should_stop)
    timer = threading.Timer(timeout, timed_out.set) if timeout is not None else None
    original_generator = None
    start = time.perf_counter()
    try:
        hooks.install()
        original_generator = stop_doe_on_request(problem.driver, hooks)
        if timer:
            timer.daemon = True
            timer.start()
        with random_numbers(config["seed"], OPTIMIZERS[config["optimizer"]["name"]].random):
            problem.optimize(initial)
    except StopRequested:
        pass
    finally:
        if timer:
            timer.cancel()
        hooks.remove()
        if original_generator is not None:
            problem.driver.options["generator"] = original_generator
        # TopFarmProblem.optimize() only detaches its recorder when it ends normally.
        del problem.driver._rec_mgr._recorders[:]
    seconds = time.perf_counter() - start
    if hooks.stopped:
        if hooks.last is not None:
            result = hooks.last
        else:  # stopped before any evaluation finished
            names = [term["name"] for term in terms(config["objective"])]
            result = Result(float("nan"), dict.fromkeys(names, float("nan")), initial, float("nan"))
        result.cancelled = True
        result.timed_out = timed_out.is_set()
    else:
        result = read_result(problem, config)
        if result.not_met:
            warnings.warn("The optimized layout does not meet every constraint: " + "; ".join(result.not_met) +
                          ". The optimizer treats each of these as a constraint (an epsilon bound too) and ended "
                          "without meeting them all: give it more iterations, loosen them, or start from a layout "
                          "that meets them.", stacklevel=3)
    result.seconds = seconds
    result.history = hooks.history
    return result
