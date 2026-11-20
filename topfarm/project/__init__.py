"""The TopFarm project API: build and run a wind-farm optimization from one plain config.

    from topfarm.project import TopFarmProject
    project = TopFarmProject.from_preset("aep_layout_basic")
    result = project.optimize()
"""

from .help import show_help
from .project import TopFarmProject
from .schema import ConfigError
from .validation import validate_config

__all__ = ["TopFarmProject", "validate_config", "show_help", "ConfigError"]
