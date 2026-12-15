![TopFarm Logo](docs/_static/TopFarm_logo.svg)

[![pipeline status](https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2/badges/main/pipeline.svg)](https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2/commits/main)
[![coverage report](https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2/badges/main/coverage.svg)](https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2/commits/main)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.3247031.svg)](https://doi.org/10.5281/zenodo.3247031)
[![PyPi](https://img.shields.io/pypi/v/topfarm)](https://pypi.org/project/topfarm/)
[![License](https://img.shields.io/pypi/l/topfarm)](https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2/blob/main/LICENSE)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/git/https%3A%2F%2Fgitlab.windenergy.dtu.dk%2FTOPFARM%2FTopFarm2.git/HEAD)

## TOPFARM

TOPFARM is a plant-level wind farm optimization framework developed by DTU Wind and Energy Systems. It is built on top of [OpenMDAO](https://openmdao.org/) and integrates with [PyWake](https://topfarm.pages.windenergy.dtu.dk/PyWake/) for aerodynamic wake modelling and [OptiWindNet](https://topfarm.pages.windenergy.dtu.dk/OptiWindNet/) for electrical cable network optimisation.

### Features

- **Layout optimization** - optimize turbine x/y positions subject to boundary and spacing constraints
- **Type optimization** - select turbine types to maximize AEP or economic objectives
- **Hub height optimization** - jointly optimize layout and hub heights
- **Nested optimization** - chain multiple optimization problems
- **Smart Start** - data-driven initialization to avoid poor local optima
- **Multiple drivers** - gradient-based (SLSQP, IPOPT), genetic algorithms, stochastic gradient descent
- **Recorders** - save and replay full optimization trajectories

### Quick Start

```python
import numpy as np
from topfarm import TopFarmProblem
from topfarm.cost_models.cost_model_wrappers import CostModelComponent
from topfarm.easy_drivers import EasyScipyOptimizeDriver
from topfarm.constraint_components.spacing import SpacingConstraint
from topfarm.constraint_components.boundary import XYBoundaryConstraint

# Start with a layout that satisfies the 200 m minimum spacing.
x0 = np.array([300.0, 700.0, 700.0, 300.0])
y0 = np.array([300.0, 300.0, 700.0, 700.0])
n_wt = len(x0)
boundary = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]

def aep_func(x, y, **kwargs):
    # Replace with a wake model, e.g. PyWake.
    return 4e6 - np.sum((x - 500)**2 + (y - 500)**2)

problem = TopFarmProblem(
    design_vars={'x': (x0, 0, 1000), 'y': (y0, 0, 1000)},
    cost_comp=CostModelComponent(['x', 'y'], n_wt, aep_func, maximize=True),
    constraints=[SpacingConstraint(200), XYBoundaryConstraint(boundary)],
    expected_cost=4e6,  # Scale the objective for SLSQP.
    driver=EasyScipyOptimizeDriver(),
)
cost, state, recorder = problem.optimize()
```

### High-Level Project API and GUI

`topfarm.project` describes an optimization as one plain config and runs it from Python, the command line or a local browser GUI (`python -m topfarm.project.gui`, needs `pip install "topfarm[gui]"`). Start with the [User Guide](docs/project_api/user_guide.md).

### Installation

```bash
pip install topfarm
```

For the latest development version:

```bash
pip install git+https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2.git
```

See the [Installation Guide](https://topfarm.pages.windenergy.dtu.dk/TopFarm2/installation.html) for Conda environments, developer setup, and troubleshooting.

### Source Code

The source code and issue tracker are hosted on [GitLab](https://gitlab.windenergy.dtu.dk/TOPFARM/TopFarm2) (mirror: [GitHub](https://github.com/DTUWindEnergy/TopFarm2)).

### Documentation

Full documentation, notebooks, and examples are at:
**https://topfarm.pages.windenergy.dtu.dk/TopFarm2** (mirror: [Read the Docs](https://topfarm.readthedocs.io))

### Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

### Citation

If you use TOPFARM in your research, please cite:

> Mads M. Pedersen, Mikkel Friis-Møller, Pierre-Elouan Réthoré, Ernestas Simutis, Riccardo Riva, Julian Quick, Nikolay Krasimirov Dimitrov, Jenni Rinker, & Katherine Dykes. (2025). DTUWindEnergy/TopFarm2: Release of v2.6.1 (Version v2.6.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.17540961

You can also cite all versions using the concept DOI [10.5281/zenodo.3247031](https://doi.org/10.5281/zenodo.3247031), which always resolves to the latest release.
