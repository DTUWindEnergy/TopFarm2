"""The constraint table: each constraint name, its keys, and the TopFarm constraint it builds."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .schema import Field, Issue, as_numbers, as_points


@dataclass(frozen=True)
class Constraint:
    help: str
    fields: tuple
    build: Callable            # build(settings) -> TopFarm constraint
    needs_type: bool = False   # only meaningful with a `type` design variable


def build_spacing(settings):
    from topfarm.constraint_components.spacing import SpacingConstraint, SpacingTypeConstraint

    min_spacing = settings["min_spacing"]
    if as_numbers(min_spacing) is not None:
        return SpacingTypeConstraint(np.asarray(min_spacing, dtype=float))
    return SpacingConstraint(min_spacing)


def build_xy_boundary(settings):
    from topfarm.constraint_components.boundary import ExclusionZone, InclusionZone, XYBoundaryConstraint

    if len(settings["exclusion_zones"]) == 0:  # also a NumPy array
        return XYBoundaryConstraint(np.asarray(settings["vertices"], dtype=float), boundary_type=settings["type"])
    zones = [InclusionZone(xy_boundary_outline(settings)), *map(ExclusionZone, settings["exclusion_zones"])]
    return XYBoundaryConstraint(zones, boundary_type="multi_polygon")


def build_circle_boundary(settings):
    from topfarm.constraint_components.boundary import CircleBoundaryConstraint

    return CircleBoundaryConstraint(np.asarray(settings["center"], dtype=float), settings["radius"])


def build_multi_wf_boundary(settings):
    from topfarm.constraint_components.boundary import BoundaryType, MultiWFBoundaryConstraint

    return MultiWFBoundaryConstraint(settings["geometry"], settings["wt_groups"],
                                     boundtype=BoundaryType[settings["type"].upper()])


def build_capacity(settings):
    from topfarm.constraint_components.capacity import CapacityConstraint

    return CapacityConstraint(settings["max_capacity"], settings["rated_power"])


CONSTRAINTS = {
    "spacing": Constraint(
        "Keep turbines at least min_spacing metres apart.",
        (Field("min_spacing", "number_or_numbers", "Minimum distance in metres. With a type design variable "
               "it may be a list with one distance per turbine type.", required=True),),
        build_spacing),
    "xy_boundary": Constraint(
        "Keep turbines inside a boundary given by corner points.",
        (Field("vertices", "points", "The boundary's [x, y] corner points.", required=True),
         Field("type", "choice", "How the points form the boundary.", default="convex_hull",
               choices=("convex_hull", "polygon", "rectangle", "square")),
         Field("exclusion_zones", "list", "Areas inside the boundary that turbines must stay out of: a list of "
               "polygons, each a list of [x, y] points.", default=[])),
        build_xy_boundary),
    "circle_boundary": Constraint(
        "Keep turbines inside a circle.",
        (Field("center", "point", "The circle's [x, y] centre.", required=True),
         Field("radius", "positive", "The circle's radius in metres.", required=True)),
        build_circle_boundary),
    "multi_wf_boundary": Constraint(
        "Keep each group of turbines inside its own wind-farm area.",
        (Field("geometry", "list", "One area per wind farm: corner points, or [center, radius] for circles.",
               required=True),
         Field("wt_groups", "list", "The turbine indices of each wind farm, e.g. [[0, 1], [2, 3]].",
               required=True),
         Field("type", "choice", "The shape of every area.", required=True,
               choices=("circle", "convex_hull", "polygon"))),
        build_multi_wf_boundary),
    "capacity": Constraint(
        "Keep the total installed power under max_capacity.",
        (Field("max_capacity", "positive", "Largest total installed power in MW.", required=True),
         Field("rated_power", "numbers", "Rated power in kW of each turbine type.", required=True)),
        build_capacity, needs_type=True),
}
BOUNDARIES = ("xy_boundary", "circle_boundary", "multi_wf_boundary")


def xy_boundary_outline(settings):
    """The corners of an xy_boundary in order, formed as legacy TopFarm forms them for each type."""
    points = np.asarray(settings["vertices"], dtype=float)
    if settings["type"] == "polygon":
        return points
    if settings["type"] == "convex_hull":
        from scipy.spatial import ConvexHull

        return points[ConvexHull(points).vertices]
    low, high = points.min(axis=0), points.max(axis=0)
    centre, half = (low + high) / 2, (high - low) / 2
    if settings["type"] == "square":
        half = np.full(2, half.max())
    return centre + half * np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def check_constraint_values(constraints):
    """Rules within the constraints section alone, so they run even while another section has errors."""
    issues = []
    spacing = constraints.get("spacing")
    if spacing and np.any(np.asarray(spacing["min_spacing"], dtype=float) <= 0):
        issues.append(Issue("constraints.spacing.min_spacing", "must be above 0.",
                            "Give a distance in metres, or remove the spacing constraint."))
    if len([name for name in constraints if name in BOUNDARIES]) > 1:
        issues.append(Issue("constraints", "has more than one boundary constraint.", "Keep one boundary."))
    boundary = constraints.get("xy_boundary")
    if boundary and boundary["type"] in ("convex_hull", "polygon") and len(boundary["vertices"]) < 3:
        issues.append(Issue("constraints.xy_boundary.vertices", f"has {len(boundary['vertices'])} points, but a "
                            f"{boundary['type']} needs at least 3.", "Add corner points, or set type to rectangle."))
    if boundary and any(as_points(zone) is None or len(zone) < 3 for zone in boundary["exclusion_zones"]):
        issues.append(Issue("constraints.xy_boundary.exclusion_zones", "must be polygons of at least 3 [x, y] "
                            "points each.", "e.g. [[[400, 400], [600, 400], [500, 600]]]"))
    farms = constraints.get("multi_wf_boundary")
    if farms and len(farms["geometry"]) != len(farms["wt_groups"]):
        issues.append(Issue("constraints.multi_wf_boundary.geometry",
                            f"has {len(farms['geometry'])} areas for {len(farms['wt_groups'])} groups.",
                            "Give one area per group."))
    return issues


def check_constraint_rules(constraints, design):
    """Rules that also need the design variables."""
    issues = []
    for name, settings in constraints.items():
        if CONSTRAINTS[name].needs_type and "type" not in design:
            issues.append(Issue(f"constraints.{name}", "needs a 'type' design variable.",
                                "Add design_variables.type or remove this constraint."))
    spacing = constraints.get("spacing")
    if spacing and as_numbers(spacing["min_spacing"]) is not None and "type" not in design:
        issues.append(Issue("constraints.spacing.min_spacing", "is a list, which needs a 'type' design variable.",
                            "Give one number, or add design_variables.type."))
    if "type" in design:
        n_types = int(np.max(design["type"]["upper"])) + 1
        for path, values in (("spacing.min_spacing", spacing and spacing["min_spacing"]),
                             ("capacity.rated_power", constraints.get("capacity", {}).get("rated_power"))):
            if as_numbers(values) is not None and len(values) < n_types:
                issues.append(Issue(f"constraints.{path}", f"has {len(values)} values for turbine types "
                                    f"0..{n_types - 1}.", "Give one value per turbine type."))
    farms = constraints.get("multi_wf_boundary")
    if farms:
        n_wt = len(design["x"]["initial"])
        members = [turbine for group in farms["wt_groups"] for turbine in np.ravel(group).tolist()]
        if any(not isinstance(turbine, int) for turbine in members) or sorted(members) != list(range(n_wt)):
            issues.append(Issue("constraints.multi_wf_boundary.wt_groups",
                                f"must name every turbine 0..{n_wt - 1} exactly once.",
                                "Put each turbine index in one group."))
    return issues


def build_constraints(constraints, n_wt, aggregate=False):
    """Build the TopFarm constraints. With aggregate (the sgd optimizer), spacing and the boundary
    become one DistanceConstraintAggregation, which is what that driver needs."""
    if aggregate:
        from topfarm.constraint_components.constraint_aggregation import DistanceConstraintAggregation

        boundary_name = next(name for name in constraints if name in BOUNDARIES)
        boundary = CONSTRAINTS[boundary_name].build(constraints[boundary_name])
        min_spacing = constraints["spacing"]["min_spacing"]
        return [DistanceConstraintAggregation(boundary, n_wt, min_spacing, None)]
    return [CONSTRAINTS[name].build(settings) for name, settings in constraints.items()]
