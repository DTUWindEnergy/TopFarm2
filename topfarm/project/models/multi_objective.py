"""OpenMDAO groups that combine several objectives into the one `cost` that TopFarm minimizes.

Each term is a TopFarm cost component whose `cost` output is already signed for minimizing
(a maximized value enters negated). The groups name each term's subsystem after its objective,
so `cost_comp.<name>.cost` holds that term's own cost.
"""

from openmdao.api import ExplicitComponent, Group


class WeightedSum(ExplicitComponent):
    """cost = sum(weight * term / scale)."""

    def __init__(self, names, weights, scales):
        super().__init__()
        self.names = list(names)
        self.weights = list(weights)
        self.scales = list(scales)

    def setup(self):
        for name in self.names:
            self.add_input(name, val=0.0)
        self.add_output("cost", val=0.0)
        self.add_output("cost_comp_eval", val=0.0)
        self.declare_partials("cost", self.names)

    def compute(self, inputs, outputs):
        outputs["cost"] = sum(weight * float(inputs[name][0]) / scale
                              for name, weight, scale in zip(self.names, self.weights, self.scales))

    def compute_partials(self, inputs, partials):
        for name, weight, scale in zip(self.names, self.weights, self.scales):
            partials["cost", name] = weight / scale


class WeightedSumGroup(Group):
    def __init__(self, components, weights, scales):
        super().__init__()
        self.components = components
        self.weights = weights
        self.scales = scales

    def setup(self):
        for name, component in self.components.items():
            self.add_subsystem(name, component, promotes_inputs=["*"])
        self.add_subsystem("weighted_sum", WeightedSum(self.components, self.weights, self.scales),
                           promotes_outputs=["cost", "cost_comp_eval"])
        for name in self.components:
            self.connect(f"{name}.cost", f"weighted_sum.{name}")


class EpsilonConstraintGroup(Group):
    """The first term is the objective; every other term must stay at its epsilon or better.

    A maximized term needs value >= epsilon, which is cost <= -epsilon because its cost is
    the negated value. A minimized term needs value <= epsilon.
    """

    def __init__(self, components, epsilons, directions):
        super().__init__()
        self.components = components
        self.epsilons = epsilons
        self.directions = directions

    def setup(self):
        primary, *others = self.components
        self.add_subsystem(primary, self.components[primary], promotes_inputs=["*"],
                           promotes_outputs=["cost", "cost_comp_eval"])
        for name in others:
            self.add_subsystem(name, self.components[name], promotes_inputs=["*"])
            epsilon = self.epsilons[name]
            upper = -epsilon if self.directions[name] == "maximize" else epsilon
            self.add_constraint(f"{name}.cost", upper=upper)
