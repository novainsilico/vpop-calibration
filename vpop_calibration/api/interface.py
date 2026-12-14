import pandas as pd
from pandera.typing import DataFrame
from functools import cached_property
from typing import Literal, NamedTuple, Any
import json
import os

from vpop_calibration.compatibility import optional_dependency
from vpop_calibration.structural_model.base import StructuralModel
from vpop_calibration.pynlme.model import StatisticalModel
from vpop_calibration.pynlme.data import ObsData
from vpop_calibration.pynlme.params import MixedEffectParameters
from vpop_calibration.pynlme.diagnostics import ModelDiagnostics
from vpop_calibration.pynlme.config import NlmeConfigDict
from vpop_calibration.saem.optimizer import PySaem
from vpop_calibration.saem.config import SaemConfigDict
from vpop_calibration.utils import seed_everything


class Config(NamedTuple):
    seed: int = 0
    saem: SaemConfigDict = SaemConfigDict()
    nlme: NlmeConfigDict = NlmeConfigDict()


class NlmeModel:
    def __init__(
        self,
        df: pd.DataFrame,
        input_params: dict,
        structural_model: StructuralModel,
        optim: Literal["saem"] = "saem",
        config: Config = Config(),
    ):
        seed_everything(config.seed)
        obs_data = ObsData(DataFrame(df))
        nlme_params = MixedEffectParameters.model_validate(input_params)
        self.statistical_model = StatisticalModel(
            structural_model=structural_model,
            dataset=obs_data,
            input_params=nlme_params,
            config=config.nlme,
        )
        if optim == "saem":
            self.optimizer = PySaem(model=self.statistical_model, config=config.saem)
        else:
            raise NotImplementedError
        self.diagnostics = ModelDiagnostics(self.statistical_model)

    @cached_property
    def plot(self):
        with optional_dependency("Plotting"):
            from vpop_calibration.pynlme.plot import PlottingUtility
        return PlottingUtility(self.diagnostics)

    @cached_property
    def initial_estimates(self):
        with optional_dependency("Plotting"):
            from vpop_calibration.pynlme.initial_estimates import (
                InitialValueVisualizer,
            )
        return InitialValueVisualizer(self.statistical_model.input_params)

    def get_state_dict(self) -> dict[str, Any]:
        state = {
            "statistical_model": self.statistical_model.get_state_dict(),
            "optimizer": self.optimizer.get_state_dict(),
            "diagnostics": self.diagnostics.get_state_dict(),
        }
        return state

    @classmethod
    def from_state_dict(
        cls,
        state_dict: dict[str, Any],
        df: pd.DataFrame,
        structural_model: StructuralModel,
    ) -> "NlmeModel":
        obs_data = ObsData(DataFrame(df))
        instance = cls.__new__(cls)
        instance.statistical_model = StatisticalModel.from_state_dict(
            state_dict=state_dict["statistical_model"],
            dataset=obs_data,
            structural_model=structural_model,
        )
        instance.optimizer = PySaem.from_state_dict(
            state_dict["optimizer"], model=instance.statistical_model
        )
        instance.diagnostics = ModelDiagnostics.from_state_dict(
            state_dict["diagnostics"], instance.statistical_model
        )
        return instance

    def save(self, f: str | bytes | os.PathLike):
        state_dict = self.get_state_dict()
        with open(f, "w") as file:
            json.dump(state_dict, file)

    @classmethod
    def load(
        cls,
        f: str | bytes | os.PathLike,
        df: pd.DataFrame,
        struct_model: StructuralModel,
    ) -> "NlmeModel":
        with open(f, "r") as file:
            state_dict = json.load(file)
        return NlmeModel.from_state_dict(
            state_dict=state_dict, df=df, structural_model=struct_model
        )

    def sample_conditional_distribution(
        self,
        nb_samples: int = 100,
    ) -> None:
        optimizer_last_state = getattr(self.optimizer, "mh_state", None)
        self.diagnostics.sample_conditional_distribution(
            nb_samples=nb_samples, optimizer_last_state=optimizer_last_state
        )
