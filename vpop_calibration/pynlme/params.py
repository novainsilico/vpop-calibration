from pydantic import BaseModel, Field, model_validator, ConfigDict
import numpy as np
from typing import Literal, Optional, get_args, Any
from typing_extensions import Self

from vpop_calibration.pynlme.data import ObsData

TransformFunction = Literal["log", "logit"]


class Constraint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    low: float | None = None
    high: float | None = None
    transform: TransformFunction = "log"

    # Not to be user-specified:
    shift: float = 0.0
    scale: float = 1.0

    def model_post_init(self, context: Any) -> None:
        if self.low is not None:
            self.shift = self.low
        else:
            self.shift = 0.0
        if self.high is not None:
            self.transform = "logit"
            self.scale = self.high - self.shift
        else:
            self.transform = "log"
            self.scale = 1.0


def transform_param(x: float, const: Constraint) -> float:
    if const.transform == "log":
        return np.log(x - const.shift)
    elif const.transform == "logit":
        shifted_x = (x - const.shift) / const.scale
        return np.log(shifted_x / (1 - shifted_x))
    else:
        raise NotImplementedError(
            f"The following transforms are currently supported: {get_args(TransformFunction)}"
        )


class PopulationParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # initial value for the parameter in the physical scale (i.e. untransformed)
    # its log (or logit if transformed) is used as the starting mean of the underlying
    # random effects distribution
    initial_value: float = Field(ge=0)
    constraint: Constraint = Constraint()

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        if self.constraint.low is not None and self.initial_value < self.constraint.low:
            raise ValueError("Initial value cannot be lower than lower bound.")
        if self.constraint.high is not None and self.initial_value > self.constraint.high:
            raise ValueError("Initial value cannot be larger than higher bound.")
        return self

    @property
    def transformed_initial_value(self) -> float:
        return transform_param(self.initial_value, self.constraint)


class ModelIntrinsicParam(PopulationParameter):
    # Model intrinsic parameters are just simple population parameters
    pass


class CovariateEffect(BaseModel):
    model_config = ConfigDict(extra="forbid")
    coef_name: str
    initial_value: float


# A RandomEffectParameter is a PopulationParameter with inter-individual variability (an initial omega) and optional covariate effects
class RandomEffectParameter(PopulationParameter):
    # initial VARIANCE of the log (or logit if constraints) of the parameter
    initial_omega: float = Field(ge=0)
    # optional covariate effects, see docs/nlme_model.md
    covariate_effects: Optional[dict[str, CovariateEffect]] = None

    @property
    def transformed_initial_value(self) -> float:
        return transform_param(self.initial_value, self.constraint)


ErrorType = Literal["additive", "proportional", "combined", "survival"]

error_components: dict[ErrorType, tuple[bool, bool]] = {
    # (additive used, proportional used)
    "additive": (True, False),
    "proportional": (False, True),
    "combined": (True, True),
    "survival": (False, False),
}


class ErrorModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    error_type: ErrorType
    initial_variance: float | None = Field(default=None, ge=0)
    initial_variance_add: float | None = Field(default=None, ge=0)
    initial_variance_prop: float | None = Field(default=None, ge=0)

    @property
    def active_components(self) -> tuple[bool, bool]:
        return error_components[self.error_type]

    @model_validator(mode="after")
    def check_error_components(self) -> Self:
        if self.error_type == "combined":
            if self.initial_variance is not None:
                raise ValueError(
                    "error_type='combined' uses initial_variance_add and initial_variance_prop, not initial_variance"
                )
            if self.initial_variance_add is None or self.initial_variance_prop is None:
                raise ValueError(
                    "error_type='combined' requires both initial_variance_add and initial_variance_prop"
                )
        elif self.error_type == "additive" or self.error_type == "proportional":
            if self.initial_variance_add is not None or self.initial_variance_prop is not None:
                raise ValueError(
                    f"error_type='{self.error_type}' uses initial_variance, "
                    "not initial_variance_add/initial_variance_prop"
                )
            if self.initial_variance is None:
                raise ValueError(
                    f"error_type='{self.error_type}' requires initial_variance"
                )
        elif self.error_type == "survival":
            if any(
                [
                    self.initial_variance,
                    self.initial_variance_add,
                    self.initial_variance_prop,
                ]
            ):
                raise ValueError(
                    "Survival error type requires no initial_variance to be defined"
                )
        return self

    @property
    def variance_components(self) -> tuple[float, float]:
        return {
            "additive": (self.initial_variance, 0.0),
            "proportional": (0.0, self.initial_variance),
            "combined": (self.initial_variance_add, self.initial_variance_prop),
            "survival": (0.0, 0.0),
        }[self.error_type]


class GaussianParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    initial_value: float


class TimeToEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hazard_name: str  # name of the hazard variable in the structural model
    coefficients: dict[str, GaussianParameter]


class MixedEffectParameters(BaseModel):
    """Main configuration class for mixed effects parameters (population parameters)"""

    model_config = ConfigDict(extra="forbid")
    model_intrinsic: dict[str, ModelIntrinsicParam] = {}
    random_effect_parameters: dict[str, RandomEffectParameter] = {}
    covariates: list[str] = []
    error_model: dict[str, ErrorModel]
    time_to_event: TimeToEvent | None = None

    # Properties to be assigned after initialization
    beta_init: list[float] = []
    beta_names: list[str] = []
    omega_init: list[float] = []
    mu_mi_init: list[float] = []
    effect_covariate_names: list[str] = []
    covariate_coeff_names: list[str] = []
    surv_coeff_init: list[float] = []
    surv_coeff_names: list[str] = []

    @model_validator(mode="after")
    def check_param_uniqueness(self) -> Self:
        unique_param_lists = [
            self.random_effect_names,
            self.mi_names,
            self.covariates,
            self.covariate_coeff_names,
        ]
        for i, params1 in enumerate(unique_param_lists):
            for params2 in unique_param_lists[i + 1 :]:
                intersect = set.intersection(set(params1), set(params2))
                if intersect != set():
                    raise ValueError(
                        f"Some parameters are defined multiple times: {intersect}"
                    )
        # Covariates are data columns, not parameters: a covariate may be
        # used both as a structural model input and in a covariate effect (design
        # matrix input). It must however not clash with an estimated parameter name.
        estimated_names = set(
            self.random_effect_names + self.mi_names + self.covariate_coeff_names
        )
        intersect = estimated_names.intersection(self.effect_covariate_names)
        if intersect != set():
            raise ValueError(
                f"Some covariates share their name with a model parameter: {intersect}"
            )
        return self

    @property
    def mi_names(self) -> list[str]:
        return list(self.model_intrinsic.keys())

    @property
    def random_effect_names(self) -> list[str]:
        return list(self.random_effect_parameters.keys())

    @property
    def continuous_output_names(self) -> list[str]:
        return list(self.error_model.keys())

    @property
    def survival_output_names(self) -> list[str]:
        if self.time_to_event is not None:
            return [
                "log_" + self.time_to_event.hazard_name,
                "cumulative_" + self.time_to_event.hazard_name,
            ]
        else:
            return []

    @property
    def nb_continuous_outputs(self) -> int:
        return len(self.continuous_output_names)

    @property
    def all_output_names(self) -> list[str]:
        return self.continuous_output_names + self.survival_output_names

    @property
    def nb_outputs(self) -> int:
        return len(self.all_output_names)

    @property
    def descriptors(self) -> list[str]:
        return self.mi_names + self.random_effect_names + self.covariates

    def model_post_init(self, context: Any) -> None:
        covariate_set = set()
        self.beta_init = []
        self.beta_names = []
        self.omega_init = []
        self.covariate_coeff_names = []
        for random_effect_name, random_effect in self.random_effect_parameters.items():
            self.beta_names.append(random_effect_name)
            self.beta_init.append(random_effect.transformed_initial_value)
            self.omega_init.append(random_effect.initial_omega)
            if random_effect.covariate_effects is not None:
                for cov_name, cov_val in random_effect.covariate_effects.items():
                    covariate_set.add(cov_name)
                    self.beta_names.append(cov_val.coef_name)
                    self.beta_init.append(cov_val.initial_value)
                    self.covariate_coeff_names.append(cov_val.coef_name)
        self.effect_covariate_names = list(covariate_set)

        self.mu_mi_init = []
        for _, mi_val in self.model_intrinsic.items():
            self.mu_mi_init.append(mi_val.transformed_initial_value)

        self.surv_coeff_init = []
        self.surv_coeff_names = []
        if self.time_to_event is not None:
            for name, param in self.time_to_event.coefficients.items():
                self.surv_coeff_init.append(param.initial_value)
                self.surv_coeff_names.append(name)

    def validate_data(self, data: ObsData) -> None:
        """Validate an observed data set against the NLME parameters.

        This effectively checks that the supplied columns contain the necessary covariates, and the output names are consistent.
        """
        descriptors_known_params = set(self.covariates + self.effect_covariate_names)
        assert set(data.descriptors_known) == set(
            descriptors_known_params
        ), f"Discrepancy between descriptor set and data set columns. The data set informs \n{data.descriptors_known}\n The input parameters inform\n{descriptors_known_params}"

        assert set(self.all_output_names) == set(
            data.all_output_names
        ), f"Discrepancy in output names. The data set contains \n{data.all_output_names}\n The input parameters contain \n{self.all_output_names}"

        assert (self.time_to_event is not None) == (
            "event_time" in data.patients_df.columns
        )

        if self.time_to_event is not None:
            assert self.time_to_event.hazard_name == data.hazard_name

    def get_state_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_defaults=True)

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, Any]) -> "MixedEffectParameters":
        instance = cls.model_validate(state_dict)
        return instance
