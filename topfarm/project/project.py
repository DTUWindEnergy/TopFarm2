"""TopFarmProject: a wind-farm optimization built from one plain config."""

import warnings

from . import run, study
from .build import build_problem
from .models import objective_direction
from .presets import load_preset
from .saved_runs import load_saved_config, save_run
from .schema import ConfigError
from .validation import errors, validate_config


class TopFarmProject:
    """Validate a config, build its TopFarm problem, and run it.

    Pass the config as one dict or as keyword sections:
    TopFarmProject(config) or TopFarmProject(design_variables=..., objective=..., ...).
    The constructor raises ConfigError listing every problem in the config.
    """

    def __init__(self, config=None, **sections):
        issues, canonical = validate_config({**(config or {}), **sections})
        if errors(issues):
            raise ConfigError(errors(issues))
        for issue in issues:
            warnings.warn(str(issue), stacklevel=2)
        self.config = canonical
        self.direction = objective_direction(canonical["objective"], canonical["model"])
        self.problem = build_problem(canonical)  # the legacy TopFarmProblem, for low-level use
        run.fill_normalization_scales(self.problem, self.config)
        self.result = None

    @classmethod
    def from_preset(cls, name, **sections):
        """A preset config, with any section replaced by the one you pass."""
        return cls({**load_preset(name), **sections})

    @classmethod
    def from_saved(cls, folder, warm_start=True):
        """The project of a saved run; with warm_start it starts from that run's final layout."""
        return cls(load_saved_config(folder, warm_start))

    def __repr__(self):
        objective = self.config["objective"]
        name = objective if isinstance(objective, str) else objective["method"]
        n_wt = len(self.config["design_variables"]["x"]["initial"])
        return f"TopFarmProject({name}, {n_wt} turbines, {self.config['optimizer']['name']})"

    def evaluate(self, state=None):
        """The objective at the current layout, or at `state` (e.g. {'x': [...], 'y': [...]})."""
        return run.evaluate(self.problem, self.config, state)

    def evaluate_gradients(self):
        """d(objective)/dx and d(objective)/dy at the current layout."""
        return run.evaluate_gradients(self.problem, self.config)

    def optimize(self, save_dir=None, progress=None, cancel_event=None, timeout=None):
        """Run the optimizer and return a run.Result.

        progress(dict) is called after every model evaluation, with the keys evaluation (its
        number), value and state (the layout). Setting cancel_event (a
        threading.Event) or passing timeout (seconds) stops early; the result then holds the
        last finished evaluation and says cancelled=True. save_dir writes the run to a folder.
        """
        self.result = run.optimize(self.problem, self.config, progress, cancel_event, timeout)
        if save_dir is not None:
            folder = save_run(save_dir, self.config, self.result)
            self.plot(save=folder / "layout.png")
        return self.result

    def summary(self):
        from .summary import project_summary

        return project_summary(self)

    def plot(self, ax=None, save=None):
        """Draw the boundary and the initial and current layouts; returns the matplotlib figure."""
        from .plotting import plot_layout

        return plot_layout(self, ax=ax, save=save)

    def animate(self, save, frames=60, milliseconds=100):
        """Write a GIF of the last optimize() run: the layout after each evaluation."""
        from .plotting import animate_layout

        return animate_layout(self, save, frames, milliseconds)

    def run_study(self, cases, save_dir=None, workers=1, progress=None, cancel_event=None):
        """Optimize a copy of this project once per case; see topfarm.project.study."""
        return study.run_study(self.config, cases, save_dir, workers, progress, cancel_event)

    def compare_optimizers(self, optimizers, **study_options):
        return self.run_study(study.compare_optimizers(optimizers), **study_options)

    def parameter_sweep(self, path, values, **study_options):
        return self.run_study(study.parameter_sweep(path, values), **study_options)

    def seed_repeats(self, seeds, **study_options):
        return self.run_study(study.seed_repeats(seeds), **study_options)

    def smart_start(self, resolution=50, seed=None):
        """Make the best points of a wake-aware AEP map the start layout; later runs start there."""
        layout = study.smart_start(self.problem, self.config, resolution, seed)
        for name, values in layout.items():
            self.config["design_variables"][name]["initial"] = values
        return layout

    def multi_start(self, n, seed=None, **study_options):
        return self.run_study(study.multi_start(self.config, n, seed), **study_options)
