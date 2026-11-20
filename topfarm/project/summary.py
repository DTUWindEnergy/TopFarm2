"""A short text summary of a project, read from its canonical config."""

from .schema import as_numbers


def short(value):
    """A one-line description of a config value."""
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, (bool, int, float)) or value is None:
        return str(value)
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key}: {short(item)}" for key, item in value.items() if item is not None) + "}"
    numbers = as_numbers(value)
    if numbers is not None and len(numbers) > 4:
        return f"{len(numbers)} values from {numbers.min():.4g} to {numbers.max():.4g}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(short(item) for item in value[:4]) + (", ..." if len(value) > 4 else "") + "]"
    if callable(value) and hasattr(value, "__name__"):
        return f"function {value.__name__}"
    return f"{type(value).__name__} object"


def project_summary(project):
    config = project.config
    objective = config["objective"]
    if isinstance(objective, str):
        lines = [f"Objective: {objective} ({project.direction})"]
    else:
        parts = [short(term) for term in objective["terms"]]
        lines = [f"Objective: {objective['method']} ({project.direction}) of " + ", ".join(parts)]
    design = config["design_variables"]
    lines.append(f"Turbines: {len(design['x']['initial'])}")
    for name, spec in design.items():
        bounds = "" if spec["lower"] is None else f", between {short(spec['lower'])} and {short(spec['upper'])}"
        lines.append(f"  {name}: {short(spec['initial'])}{bounds}")
    lines.append("Model:")
    lines += [f"  {key}: {short(value)}" for key, value in config["model"].items()
              if value is not None and not (isinstance(value, dict) and not value)]
    lines.append("Constraints:" + ("" if config["constraints"] else " none"))
    lines += [f"  {name}: {short(settings)}" for name, settings in config["constraints"].items()]
    optimizer = config["optimizer"]
    lines.append(f"Optimizer: {optimizer['name']} {short(optimizer['options'])}")
    if config["seed"] is not None:
        lines.append(f"Seed: {config['seed']}")
    result = project.result
    if result is not None:
        status = "cancelled" if result.cancelled else "finished"
        lines.append(f"Last run: {status} in {result.seconds:.1f} s, value {result.value:.6g}, "
                     f"constraint violation {result.constraint_violation:.3g}")
        if len(result.objectives) > 1:
            lines += [f"  {name}: {value:.6g}" for name, value in result.objectives.items()]
        lines += [f"  not met: {text}" for text in result.not_met]
    return "\n".join(lines)
