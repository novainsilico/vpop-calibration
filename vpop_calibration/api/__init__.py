from importlib import import_module
from importlib.util import find_spec

from vpop_calibration.api.interface import (
    NlmeModel,
    NlmeConfigDict,
    SaemConfigDict,
)
from vpop_calibration.compatibility import optional_dependency
from vpop_calibration.saem.config import Config
from vpop_calibration.structural_model.analytical import StructuralAnalytical
from vpop_calibration.structural_model.simwork import (
    StructuralJinko,
    JinkoModelBinding,
)
from vpop_calibration.data_generation import (
    generate_synthetic_data,
    generate_training_data,
)

# Names backed by optional dependencies: name -> (module, backend package)
_lazy_imports = {
    "GP": ("vpop_calibration.model.gp", "gpytorch"),
    "StructuralGp": ("vpop_calibration.structural_model.gp", "gpytorch"),
    "StructuralSbml": ("vpop_calibration.structural_model.sbml", "roadrunner"),
}


def __getattr__(name: str):
    if name not in _lazy_imports:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, _ = _lazy_imports[name]
    with optional_dependency(name):
        value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    "StructuralAnalytical",
    "StructuralJinko",
    "JinkoModelBinding",
    "NlmeModel",
    "Config",
    "NlmeConfigDict",
    "SaemConfigDict",
    "generate_synthetic_data",
    "generate_training_data",
] + [name for name, (_, backend) in _lazy_imports.items() if find_spec(backend)]
