# TopFarm Project API Notebooks

The tutorial notebooks for `topfarm.project`, in reading order. Each one runs on its own, top to
bottom, in about a minute. The [user guide](../../project_api/user_guide.md) covers the same ground in prose.

1. `Project_API_Quick_Start.ipynb`: optimize the IEA Task 37 farm in a few lines, then plot,
   animate, save and continue the run.
2. `Project_API_Guided_Project_Build.ipynb`: write your own project section by section, with the
   help and the checks, then build, run and save it as JSON.
3. `Project_API_Optimizers_And_Scaling.ipynb`: why a run can stop too early, and what helps: the
   expected cost, the iteration limit, other optimizers, random starts and a time limit.
4. `Project_API_Studies.ipynb`: one project, many runs: compare optimizers, sweep a setting, random
   starts, seeds, and your own cases saved to a folder.
5. `Project_API_MultiObjective_Examples.ipynb`: several objectives, with weighted sums and epsilon
   constraints: energy and money, energy against cable length, and a limit that cannot be met.
6. `Simple_Topfarm_optiwindnet.ipynb`: the cost of the cable network, routed by OptiWindNet, as
   the objective (needs `optiwindnet`).
7. `Project_API_Wake_Models_Discovery.ipynb`: the wake and turbulence models, exact and
   finite-difference gradients, and a neighbouring farm.
8. `Project_API_Advanced_Models_Workflows.ipynb`: your own cost function, a ready component, AEP
   with load limits, and PyWake objects instead of names.
9. `Project_API_More_Features.ipynb`: features from the classic notebooks: wake steering, hub
   height with wind shear, exclusion zones, smart start, a water-depth limit, CO₂ payback time,
   turbine types in a study, and your own OpenMDAO driver.
10. `Project_API_From_Classic_TopFarm.ipynb`: four classic examples, each followed by the same
    problem as a project and both results, which agree.
11. `API_demo.ipynb`: a tour of every feature in the order of the GUI's tabs (setup, run, study,
    help), then what only Python does, and the command line.

The GUI edits the same configs: `python -m topfarm.project.gui`.

## Coming from the classic notebooks

Where each classic notebook in `docs/notebooks/` is covered for projects. "Classic API only"
means the project API has no setting for it; the classic `TopFarmProblem` still does it, and
`project.problem` gives you one to start from.

| Classic notebook | For projects |
|---|---|
| `problems` | From Classic TopFarm, section 1; Quick Start |
| `constraints` | Guided Project Build, section 4; From Classic TopFarm, section 2 |
| `design_variables` | Guided Project Build, section 2 (`x`, `y`, `z`, `type`, `yaw`) |
| `drivers` | From Classic TopFarm, section 2; Optimizers and Scaling, section 4 |
| `external_drivers` | More Features, section 8 (`openmdao_driver`) |
| `sgd_slsqp_comparison` | the `sgd` optimizer (used in Simple TopFarm OptiWindNet) |
| `bathymetry` | From Classic TopFarm, section 4; More Features, section 5 |
| `exclusion_zones` | More Features, section 3 (`exclusion_zones`) |
| `neighbouring_turbines` | From Classic TopFarm, section 3; Wake Models Discovery, section 5 |
| `layout_and_loads` | Advanced Models Workflows, section 5 (`aep_load`) |
| `hub_height_optimization` | More Features, section 2 (`z` with `shear_exponent`) |
| `unconstrained_wake_steering` | More Features, section 1 (`yaw` with `deflection_model`; `x` and `y` are always design variables) |
| `wake_steering_and_loads` | `yaw` with `aep_load`, from Python (no notebook) |
| `smart_start_with_predefined_types` | More Features, section 4 (`smart_start()`, one turbine type) |
| `nested_optimization_type_and_positions` | More Features, section 7 (types held fixed in a study) |
| `example_randomize_type_and_position_with_specific_boundaries` | `type` with `random_search`; turbine-specific boundaries: classic API only |
| `joint_multi_wf_optimization` | the `multi_wf_boundary` constraint (no notebook) |
| `cables` | Simple TopFarm OptiWindNet (`network_cost`); the cost model around it: a `custom` objective |
| `economic_cost_models` | the `npv` and `irr` objectives (Several Objectives, section 1); other cost models: a `custom` objective |
| `co2_emissions` | More Features, section 6 |
| `turbine_specific_boundaries` | classic API only |
| `regular_grid_optimization` | classic API only |
| `wind_farm_cluster` | classic API only |
