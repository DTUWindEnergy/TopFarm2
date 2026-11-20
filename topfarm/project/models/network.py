"""Cable-network cost objective, computed by OptiWindNet."""

import numpy as np

from ..schema import Field, Issue
from .basic import full_evaluations

DEFAULT_ROUTER_OPTIONS = {"time_limit": 0.5, "mip_gap": 0.005}

NETWORK_FIELDS = (
    Field("substations", "points", "Substation [x, y] positions. They stay fixed.", required=True),
    Field("cables", "list", "Cable types as [capacity, cost per metre] pairs, e.g. [[3, 206], [5, 287]].",
          required=True),
    Field("solver", "choice", "MILP solver that routes the cables. OptiWindNet always installs ortools; "
          "the others need their own package.", default="ortools",
          choices=("ortools", "highs", "gurobi", "cplex", "cbc", "scip")),
    Field("router_options", "dict", f"Options for OptiWindNet's MILPRouter, on top of {DEFAULT_ROUTER_OPTIONS}.",
          default={}),
    Field("border", "points", "Optional border polygon the cables must stay inside."),
    Field("obstacles", "list", "Optional list of obstacle polygons the cables must avoid."),
    Field("buffer", "number", "Grow the border and shrink the obstacles by this distance in metres.", default=0.0),
)


def check_buffer(model, design):
    if model["buffer"] < 0:
        return [Issue("model.buffer", "must be 0 or more.", "Give a distance in metres.")]
    if model["buffer"] > 0 and model["border"] is None and not model["obstacles"]:
        return [Issue("model.buffer", "has no border or obstacles to apply to.", "Add model.border, or set it to 0.")]
    return []


def build_network_cost(model, design, n_wt):
    from optiwindnet.api import MILPRouter, WindFarmNetwork
    from topfarm.cost_models.electrical.optiwindnet_wrapper import WFNComponent

    turbines = np.column_stack([design["x"]["initial"], design["y"]["initial"]]).astype(float)
    substations = np.asarray(model["substations"], dtype=float)
    cables = [tuple(cable) for cable in model["cables"]]
    router = MILPRouter(solver_name=model["solver"], **{**DEFAULT_ROUTER_OPTIONS, **model["router_options"]})
    component = WFNComponent(turbines, substations, cables, router=router)
    component.objective = True
    full_evaluations(component)
    if model["border"] is not None or model["obstacles"]:
        border = np.empty((0, 2)) if model["border"] is None else np.asarray(model["border"], dtype=float)
        obstacles = [np.asarray(obstacle, dtype=float) for obstacle in model["obstacles"] or []]
        component.wfn = WindFarmNetwork(cables=cables, turbinesC=turbines, substationsC=substations,
                                        borderC=border, obstacleC_=obstacles, router=router)
        if model["buffer"] > 0:
            component.wfn.add_buffer(model["buffer"])
    return component
