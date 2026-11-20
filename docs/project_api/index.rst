.. _project_api:

High-Level API and GUI Docs
===========================

The ``topfarm.project`` layer describes an optimization as one plain config, checks it, and runs
it through the legacy ``TopFarmProblem``; a local browser GUI edits the same config.

- Start with :download:`User Guide <user_guide.md>`: task by task, every code block runs.
- :download:`API Quick Reference <quick_reference.md>`: every public name on one page.
- The tutorial notebooks, listed below in reading order.
- ``topfarm/project/ARCHITECTURE.md``: how the package works inside, with a file list per
  workflow. Read it before changing the code.
- :download:`Master prompt <master_prompt_topfarm_api_gui.md>`: a specification of the whole API
  and GUI, written for an AI agent to build a customized variant.

If these documents drift, the user guide and the quick reference are corrected first: their
tests check them against the code.

.. toctree::
    :caption: Tutorial notebooks
    :maxdepth: 1

    /notebooks/project_api/Project_API_Quick_Start
    /notebooks/project_api/Project_API_Guided_Project_Build
    /notebooks/project_api/Project_API_Optimizers_And_Scaling
    /notebooks/project_api/Project_API_Studies
    /notebooks/project_api/Project_API_MultiObjective_Examples
    /notebooks/project_api/Simple_Topfarm_optiwindnet
    /notebooks/project_api/Project_API_Wake_Models_Discovery
    /notebooks/project_api/Project_API_Advanced_Models_Workflows
    /notebooks/project_api/Project_API_More_Features
    /notebooks/project_api/Project_API_From_Classic_TopFarm
    /notebooks/project_api/API_demo
