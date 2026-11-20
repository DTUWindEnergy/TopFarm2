"""The optimizer table: each optimizer name, its library, its options, and the driver it builds."""

import copy
from dataclasses import dataclass
from typing import Callable

from .schema import Field


@dataclass(frozen=True)
class Optimizer:
    library: str
    help: str
    fields: tuple
    build: Callable       # build(options, seed) -> OpenMDAO driver
    constraints: str        # "native", "penalty" (TopFarm adds them to the cost), "aggregated" or "none"
    integers: bool = False  # can optimize the integer `type` design variable
    random: bool = False    # draws random numbers, so the config's seed matters
    needs_bounds: bool = False  # searches between lower and upper, so every variable needs both


def _scipy(method):
    def build(options, seed):
        from topfarm.easy_drivers import EasyScipyOptimizeDriver

        # EasyScipyOptimizeDriver only accepts SLSQP and COBYLA, so build it as SLSQP and switch
        # the method afterwards; OpenMDAO checks the name when the driver runs.
        driver = EasyScipyOptimizeDriver("SLSQP", options["maxiter"], options["tol"], options["disp"],
                                         **options["settings"])
        driver.options["optimizer"] = method
        return driver

    return build


def _doe(generator_name):
    def build(options, seed):
        from openmdao.api import (DOEDriver, FullFactorialGenerator, LatinHypercubeGenerator, ListGenerator,
                                  UniformGenerator)

        if generator_name == "lhs":
            generator = LatinHypercubeGenerator(options["num_samples"], seed=seed)
        elif generator_name == "uniform":
            generator = UniformGenerator(options["num_samples"], seed=seed)
        elif generator_name == "full_factorial":
            generator = FullFactorialGenerator(options["levels"])
        else:
            generator = ListGenerator(options["cases"])
        return DOEDriver(generator)

    return build


def build_ga(options, seed):
    from topfarm.easy_drivers import EasySimpleGADriver

    return EasySimpleGADriver(max_gen=options["maxiter"], pop_size=options["pop_size"], Pm=options["Pm"],
                              Pc=options["Pc"], elitism=options["elitism"], bits=options["bits"],
                              random_state=seed)


def build_random_search(options, seed):
    from topfarm.drivers import random_search_driver as rs
    from topfarm.easy_drivers import EasyRandomSearchDriver

    randomizers = {
        "circle": rs.RandomizeTurbinePosition_Circle,
        "square": rs.RandomizeTurbinePosition_Square,
        "normal": rs.RandomizeTurbinePosition_Normal,
        "type_and_position": rs.RandomizeTurbineTypeAndPosition,
    }
    randomize = randomizers[options["randomizer"]](max_step=options["max_step"])
    return EasyRandomSearchDriver(randomize, max_iter=options["maxiter"], max_time=options["max_time"])


def build_sgd(options, seed):
    from topfarm.easy_drivers import EasySGDDriver

    return EasySGDDriver(maxiter=options["maxiter"], learning_rate=options["learning_rate"],
                         gamma_min_factor=options["gamma_min_factor"], speedupSGD=options["speedupSGD"],
                         sgd_thresh=options["sgd_thresh"])


def build_ipopt(options, seed):
    from topfarm.easy_drivers import EasyPyOptSparseIPOPT

    driver = EasyPyOptSparseIPOPT(max_iter=options["maxiter"])
    driver.opt_settings.update(options["settings"])
    return driver


def build_snopt(options, seed):
    from topfarm.easy_drivers import EasyPyOptSparseSNOPT

    driver = EasyPyOptSparseSNOPT(major_iteration_limit=options["maxiter"])
    driver.opt_settings.update(options["settings"])
    return driver


def build_openmdao_driver(options, seed):
    return copy.deepcopy(options["driver"])  # a driver serves one problem only, and a study builds many


def available(name):
    """False when an optional solver library is missing."""
    if OPTIMIZERS[name].library != "pyoptsparse":
        return True
    from importlib.util import find_spec

    from topfarm import easy_drivers

    # easy_drivers replaces a driver class by PyOptSparseMissingDriver when its solver is missing.
    class_name = "EasyPyOptSparseIPOPT" if name == "ipopt" else "EasyPyOptSparseSNOPT"
    driver_class = getattr(easy_drivers, class_name, easy_drivers.PyOptSparseMissingDriver)
    return find_spec("pyoptsparse") is not None and driver_class is not easy_drivers.PyOptSparseMissingDriver


MAXITER = Field("maxiter", "count", "Maximum number of iterations.", default=200)
SETTINGS = Field("settings", "dict", "Extra options passed straight to the solver.", default={})
SCIPY_FIELDS = (
    MAXITER,
    Field("tol", "positive", "Convergence tolerance.", default=1e-8),
    Field("disp", "boolean", "Print scipy's convergence messages.", default=False),
    SETTINGS,
)
NUM_SAMPLES = Field("num_samples", "count", "Number of sampled layouts.", default=20)
DOE_LEVELS = Field("levels", "count", "Grid points per design value; the grid has levels ** (number of "
                   "design values) points, so keep it small.", default=3)
DOE_CASES = Field("cases", "list", "Cases as lists of (name, value) pairs, e.g. [[('x', [...]), ('y', [...])]].",
                  required=True)
GA_FIELDS = (
    Field("maxiter", "count", "Number of generations.", default=100),
    Field("pop_size", "count", "Population size.", default=25),
    Field("Pm", "number", "Mutation probability. Default: chosen by the driver."),
    Field("Pc", "number", "Crossover probability.", default=0.5),
    Field("elitism", "boolean", "Keep the best point of each generation.", default=True),
    Field("bits", "dict", "Bits of resolution per continuous variable, e.g. {'x': 16, 'y': 16}. "
          "Variables not listed are treated as integers.", default={}),
)
RANDOM_SEARCH_FIELDS = (
    Field("maxiter", "count", "Maximum number of moves.", default=100),
    Field("max_time", "positive", "Maximum run time in seconds.", default=600.0),
    Field("randomizer", "choice", "How each move is drawn. 'type_and_position' also changes turbine types.",
          default="circle", choices=("circle", "square", "normal", "type_and_position")),
    Field("max_step", "positive", "Largest move in metres. Default: chosen by the randomizer."),
)
SGD_FIELDS = (
    Field("maxiter", "count", "Number of iterations.", default=100),
    Field("learning_rate", "positive", "Step size.", default=10.0),
    Field("gamma_min_factor", "positive", "Initial constraint multiplier.", default=0.01),
    Field("speedupSGD", "boolean", "Switch to constraint-only steps near the end.", default=False),
    Field("sgd_thresh", "positive", "Threshold for the speed-up switch.", default=0.1),
)

OPTIMIZERS = {
    "SLSQP": Optimizer("scipy", "Gradient-based; handles constraints. The default.",
                       SCIPY_FIELDS, _scipy("SLSQP"), "native"),
    "COBYLA": Optimizer("scipy", "Gradient-free; handles constraints.",
                        SCIPY_FIELDS, _scipy("COBYLA"), "native"),
    "shgo": Optimizer("scipy", "Global search (simplicial homology); handles constraints. Needs bounds.",
                      SCIPY_FIELDS, _scipy("shgo"), "native", needs_bounds=True),
    "L-BFGS-B": Optimizer("scipy", "Gradient-based; bounds only, no constraints.",
                          SCIPY_FIELDS, _scipy("L-BFGS-B"), "none"),
    "Nelder-Mead": Optimizer("scipy", "Gradient-free simplex; bounds only, no constraints.",
                             SCIPY_FIELDS, _scipy("Nelder-Mead"), "none"),
    "doe_lhs": Optimizer("doe", "Evaluate Latin-hypercube samples within the bounds; keep the best.",
                         (NUM_SAMPLES,), _doe("lhs"), "penalty", random=True, needs_bounds=True),
    "doe_uniform": Optimizer("doe", "Evaluate uniform random samples within the bounds; keep the best.",
                             (NUM_SAMPLES,), _doe("uniform"), "penalty", random=True,
                             needs_bounds=True),
    "doe_full_factorial": Optimizer("doe", "Evaluate a full grid over the bounds; keep the best.",
                                    (DOE_LEVELS,), _doe("full_factorial"), "penalty", needs_bounds=True),
    "doe_list": Optimizer("doe", "Evaluate the layouts you list; keep the best.",
                          (DOE_CASES,), _doe("list"), "penalty"),
    "ga": Optimizer("ga", "Genetic algorithm. Handles the integer type design variable.",
                    GA_FIELDS, build_ga, "penalty", integers=True, random=True,
                    needs_bounds=True),
    "random_search": Optimizer("random_search", "Random moves of x, y (and type), keeping each improvement. "
                               "Needs bounds, which an xy_boundary or circle_boundary gives.",
                               RANDOM_SEARCH_FIELDS, build_random_search, "penalty", integers=True,
                               random=True, needs_bounds=True),
    "sgd": Optimizer("sgd", "Stochastic gradient descent of x and y. Needs a spacing and one boundary "
                     "constraint, which are combined into one, and no bounds. A penalty method, so it can end "
                     "slightly past its limits, which the result then reports.", SGD_FIELDS, build_sgd, "aggregated"),
    "ipopt": Optimizer("pyoptsparse", "Interior-point, gradient-based; handles constraints. Needs pyoptsparse.",
                       (MAXITER, SETTINGS), build_ipopt, "native"),
    "snopt": Optimizer("pyoptsparse", "SQP, gradient-based; handles constraints. Needs pyoptsparse with SNOPT.",
                       (MAXITER, SETTINGS), build_snopt, "native"),
    "openmdao_driver": Optimizer("python", "Your own OpenMDAO driver, e.g. pymoo's. The checks assume it keeps the "
                                 "constraints itself.", (Field("driver", "object", "A ready OpenMDAO driver.", required=True),),
                                 build_openmdao_driver, "native", random=True),
}
DEFAULT_OPTIMIZER = "SLSQP"


def build_driver(optimizer, seed):
    return OPTIMIZERS[optimizer["name"]].build(optimizer["options"], seed)
