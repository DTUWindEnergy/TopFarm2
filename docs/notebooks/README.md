# TOPFARM Notebooks

This folder contains Jupyter notebooks that demonstrate TOPFARM features.
Start with **Fundamentals** if you are new to TOPFARM.

## Fundamentals

| Notebook | Description |
|----------|-------------|
| [design_variables.ipynb](design_variables.ipynb) | How to define x/y/z positions and turbine types as design variables |
| [constraints.ipynb](constraints.ipynb) | Boundary and spacing constraints: convex hull, polygon, circle |
| [drivers.ipynb](drivers.ipynb) | Overview of available optimization drivers (SLSQP, GA, SGD, random search) |
| [problems.ipynb](problems.ipynb) | Constructing and running a `TopFarmProblem` end to end |

## Layout Optimization

| Notebook | Description |
|----------|-------------|
| [exclusion_zones.ipynb](exclusion_zones.ipynb) | Layouts with exclusion zones using multi-polygon boundaries |
| [turbine_specific_boundaries.ipynb](turbine_specific_boundaries.ipynb) | Per-turbine boundary constraints for heterogeneous sites |
| [neighbouring_turbines.ipynb](neighbouring_turbines.ipynb) | Including fixed neighbouring turbines outside the design domain |
| [regular_grid_optimization.ipynb](regular_grid_optimization.ipynb) | Optimizing row/column spacing on a regular grid |
| [smart_start_with_predefined_types.ipynb](smart_start_with_predefined_types.ipynb) | Data-driven initialization with Smart Start |

## Advanced Optimization

| Notebook | Description |
|----------|-------------|
| [nested_optimization_type_and_positions.ipynb](nested_optimization_type_and_positions.ipynb) | Simultaneously optimize layout and turbine types using nested problems |
| [hub_height_optimization.ipynb](hub_height_optimization.ipynb) | Add hub height as a design variable |
| [joint_multi_wf_optimization.ipynb](joint_multi_wf_optimization.ipynb) | Jointly optimize multiple wind farms |
| [wind_farm_cluster.ipynb](wind_farm_cluster.ipynb) | Cluster-level optimization across a group of farms |
| [sgd_slsqp_comparison.ipynb](sgd_slsqp_comparison.ipynb) | Compare stochastic gradient descent with SLSQP |
| [unconstrained_wake_steering.ipynb](unconstrained_wake_steering.ipynb) | Yaw angle optimization for wake steering |

## Loads & Economics

| Notebook | Description |
|----------|-------------|
| [layout_and_loads.ipynb](layout_and_loads.ipynb) | Co-optimize layout and structural loads |
| [wake_steering_and_loads.ipynb](wake_steering_and_loads.ipynb) | Wake steering subject to load constraints |
| [economic_cost_models.ipynb](economic_cost_models.ipynb) | CAPEX/OPEX cost models and NPV optimization |
| [cables.ipynb](cables.ipynb) | Cable layout cost as part of the objective |

## Sustainability & Emissions

| Notebook | Description |
|----------|-------------|
| [co2_emissions.ipynb](co2_emissions.ipynb) | Simplified LCA manufacturing, O&M vessel, and grid-displacement CO2 as separate cost-model components |

## Site-Specific

| Notebook | Description |
|----------|-------------|
| [bathymetry.ipynb](bathymetry.ipynb) | Offshore layout with bathymetry-dependent foundation costs |
| [example_randomize_type_and_position_with_specific_boundaries.ipynb](example_randomize_type_and_position_with_specific_boundaries.ipynb) | Random-search driver with type and position randomization |

## Notebook execution and parallelism

The turbine-specific boundary example computes AEP gradients with `n_cpu=1`. In PyWake 2.6.20, `aep_gradients(n_cpu=None)` enters `_aep_chunk_wrapper`, then `_multiprocessing_chunks`; `get_n_cpu(None)` resolves to `multiprocessing.cpu_count()` when MPI is inactive. `get_map_func` creates a cached `multiprocessing.Pool` of that size and distributes wind-direction chunks to its workers. Later gradient calls reuse the pool rather than starting another pool each iteration. These are separate Python processes, and each can also start numerical-library threads. See the [PyWake gradient implementation](https://topfarm.pages.windenergy.dtu.dk/PyWake/_modules/py_wake/wind_farm_models/wind_farm_model.html#WindFarmModel.aep_gradients) and [parallelization guide](https://topfarm.pages.windenergy.dtu.dk/PyWake/notebooks/gradients_parallellization.html).

Python's [`multiprocessing.cpu_count()`](https://docs.python.org/3.14/library/multiprocessing.html#multiprocessing.cpu_count) reports the system CPU count, which can exceed the CPUs available to a process under affinity or container limits. In a local profile restricted to one CPU, the original example started 16 workers; the process tree reached roughly 4.4 GiB RSS and took 55 seconds. The serial-gradient diagnostic passed at roughly 0.65 GiB and 19 seconds with all cells, turbines, flow cases, and optimizer limits retained. The diagnostic used function profiling while the original did not, so these timings indicate the overhead rather than a controlled speedup ratio. An explicit `n_cpu=1` avoids this pool; numerical thread limits alone do not bound its worker count.

The notebooks are executed once per CI pipeline, by `pixi run docs` in the docs jobs (`test_docs_build`, `pages`): it runs them as tests, saves the executed notebooks and builds the docs from them, so a notebook that fails fails the docs job. It first runs the quick checks of the notebook files (format, links), so that a problem there fails the job within seconds. The other test jobs deselect all notebook tests (marked `notebook`). To execute the notebooks locally, run `pixi run notebooks` (or `pytest --no-cov --notebooks -m notebook`). `wind_farm_cluster.ipynb` isn't executed because of its runtime; the docs show it without outputs.

