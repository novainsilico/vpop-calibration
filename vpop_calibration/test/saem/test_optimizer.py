from vpop_calibration.saem.optimizer import PySaem
from vpop_calibration.saem.config import SaemConfigDict
from vpop_calibration.pynlme.model import StatisticalModel
from vpop_calibration.pynlme.params import MixedEffectParameters
from vpop_calibration.pynlme.data import ObsData
from vpop_calibration.pynlme.config import NlmeConfigDict
from vpop_calibration.structural_model.analytical import StructuralAnalytical

import pytest
import pandas as pd
import numpy as np
import torch
from pandera.typing import DataFrame


@pytest.fixture(scope="function")
def sample_nlme_model(np_rng) -> StatisticalModel:
    input = {
        "model_intrinsic": {"mi_1": {"initial_value": 10.0}, "mi_2": {"initial_value": 1.0}},
        "random_effect_parameters": {
            "pdu_1": {
                "initial_value": 10.0,
                "initial_omega": 0.1,
                "covariate_effects": {"foo": {"coef_name": "coef_foo_pdu1", "initial_value": 0.5}},
            },
            "pdu_2": {
                "initial_value": 10.0,
                "initial_omega": 0.1,
                "covariate_effects": {"foo": {"coef_name": "coef_foo_pdu2", "initial_value": 0.5}},
                "constraint": {"low": 1.0, "high": 100.0},
            },
        },
        "error_model": {
            "out_1": {"error_type": "additive", "initial_variance": 0.1},
            "out_2": {"error_type": "proportional", "initial_variance": 0.5},
        },
        "covariates": ["pdk_1"],
    }
    params = MixedEffectParameters.model_validate(input)
    protocol_arms = ["arm-A", "arm-B"]
    patients = {
        "id": ["p1", "p2"],
        "foo": [0.0, 5.0],
        "pdk_1": [0.0, 0.0],
        "protocol_arm": protocol_arms,
    }
    outputs = ["out_1", "out_2"]
    time_steps = np.arange(0, 3.0, 1.0)
    df = pd.DataFrame.from_dict(patients)
    df = df.merge(pd.DataFrame(outputs, columns=["output_name"]), how="cross")
    df = df.merge(pd.DataFrame(time_steps, columns=["time"]), how="cross")
    df["value"] = np.abs(np_rng.normal(0, 1, df.shape[0]))
    obs_data = ObsData(DataFrame(df))

    def equations(mi_1, mi_2, pdu_1, pdu_2, pdk_1, t, protocol_ovr_1):
        out = torch.zeros_like(t)
        return torch.cat((out, out), dim=-1)

    protocol_design = pd.DataFrame(
        {"protocol_arm": ["arm-A", "arm-B"], "protocol_ovr_1": [1, 2]}
    )
    struct_model = StructuralAnalytical(
        equations=equations,
        variable_names=["out_1", "out_2"],
        protocol_design=protocol_design,
    )

    nlme_model = StatisticalModel(
        structural_model=struct_model,
        dataset=obs_data,
        input_params=params,
        config=NlmeConfigDict(nb_chains=3),
    )

    return nlme_model


def test_optimizer(sample_nlme_model):
    optim = PySaem(model=sample_nlme_model, config=SaemConfigDict())
    optim.run()


def test_state_dict(sample_nlme_model):
    # Fresh optimizer
    optim = PySaem(model=sample_nlme_model, config=SaemConfigDict())
    state_dict = optim.get_state_dict()
    new_optim = PySaem.from_state_dict(state_dict=state_dict, model=sample_nlme_model)

    assert optim.scheduler.iteration == new_optim.scheduler.iteration

    # Run the algorithm
    optim.run()
    state_dict = optim.get_state_dict()
    new_optim = PySaem.from_state_dict(state_dict=state_dict, model=sample_nlme_model)

    assert optim.pop_estimates == new_optim.pop_estimates
    assert optim.mh_state == new_optim.mh_state
    assert optim.sufficient_statistics == new_optim.sufficient_statistics
    assert optim.scheduler.iteration == new_optim.scheduler.iteration
