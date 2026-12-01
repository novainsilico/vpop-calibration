import pytest
import pandas as pd
import numpy as np
import torch

from vpop_calibration.structural_model.base import StructuralModel
from vpop_calibration.structural_model.analytical import StructuralAnalytical
from vpop_calibration.api.interface import NlmeModel


@pytest.fixture
def sample_nlme_params() -> dict:
    input = {
        "model_intrinsic": {"mi_1": {"initial_value": 10.0}},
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
            "out_3": {
                "error_type": "combined",
                "initial_variance_add": 0.1,
                "initial_variance_prop": 0.5,
            },
        },
        "covariates": ["pdk_1"],
    }
    return input


@pytest.fixture(scope="function")
def obs_data(np_rng) -> pd.DataFrame:
    protocol_arms = ["arm-A", "arm-B"]
    patients = {
        "id": ["p1", "p2"],
        "foo": [0.0, 5.0],
        "pdk_1": [0.0, 0.0],
        "protocol_arm": protocol_arms,
    }
    outputs = ["out_1", "out_2", "out_3"]
    time_steps = np.arange(0, 3.0, 1.0)
    df = pd.DataFrame.from_dict(patients)
    df = df.merge(pd.DataFrame(outputs, columns=["output_name"]), how="cross")
    df = df.merge(pd.DataFrame(time_steps, columns=["time"]), how="cross")
    df["value"] = np.abs(np_rng.normal(0, 1, df.shape[0]))
    df["task"] = df.apply(lambda r: r["output_name"] + "_" + r["protocol_arm"], axis=1)
    df = df.sample(frac=0.9, random_state=np_rng)
    return df


@pytest.fixture
def struct_model() -> StructuralModel:
    def equations(mi_1, pdu_1, pdu_2, pdk_1, t, protocol_ovr_1):
        out = torch.ones_like(t)
        return torch.cat((out, out, out), dim=-1)

    protocol_design = pd.DataFrame(
        {"protocol_arm": ["arm-A", "arm-B"], "protocol_ovr_1": [1, 2]}
    )
    struct_model = StructuralAnalytical(
        equations=equations,
        variable_names=["out_1", "out_2", "out_3"],
        protocol_design=protocol_design,
    )
    return struct_model


def test_analytical_saem(sample_nlme_params, obs_data, struct_model):
    nlme_model = NlmeModel(
        structural_model=struct_model,
        df=obs_data,
        input_params=sample_nlme_params,
    )
    nlme_model.optimizer.run()
    nlme_model.sample_conditional_distribution()
