import pytest
import pandas as pd
import numpy as np

from vpop_calibration.structural_model.simwork import (
    JinkoModelBinding,
    StructuralJinko,
)
from vpop_calibration.structural_model.base import StructuralModel
from vpop_calibration.api.interface import (
    NlmeModel,
    SaemConfigDict,
    NlmeConfigDict,
)
from vpop_calibration.saem.config import Config


@pytest.fixture
def jinko_model() -> StructuralModel:
    model = JinkoModelBinding(
        path_to_model="vpop_calibration/test/simwork_model/assets/model.json",
        path_to_solving_options="vpop_calibration/test/simwork_model/assets/options.json",
        inputs=["k_12", "k_21", "k_el", "dose", "k_a"],
        outputs=["A0", "A1", "A2"],
    )

    protocol_design = pd.DataFrame(
        {"protocol_arm": ["dose-1", "dose-10"], "dose": [1, 10]}
    )
    struct_model = StructuralJinko(model=model, protocol_design=protocol_design)
    return struct_model


@pytest.fixture(scope="function")
def obs_data(np_rng) -> pd.DataFrame:
    protocol_arms = ["dose-1", "dose-10"]
    patients = {
        "id": ["p1", "p2"],
        "k_el": [0.01, 0.1],
        "protocol_arm": protocol_arms,
    }
    outputs = ["A0", "A1", "A2"]
    time_steps = np.arange(0, 3.0, 1.0)
    df = pd.DataFrame.from_dict(patients)
    df = df.merge(pd.DataFrame(outputs, columns=["output_name"]), how="cross")
    df = df.merge(pd.DataFrame(time_steps, columns=["time"]), how="cross")
    df["value"] = np.abs(np_rng.normal(0, 1, df.shape[0]))
    df = df.sample(frac=0.7, random_state=np_rng)

    return df


@pytest.fixture
def sample_nlme_params() -> dict:
    input = {
        "model_intrinsic": {"k_a": {"initial_value": 10.0}},
        "random_effect_parameters": {
            "k_12": {
                "initial_value": 10.0,
                "initial_omega": 0.1,
            },
            "k_21": {
                "initial_value": 10.0,
                "initial_omega": 0.1,
            },
        },
        "error_model": {
            "A0": {"error_type": "additive", "initial_variance": 0.1},
            "A1": {"error_type": "additive", "initial_variance": 0.5},
            "A2": {"error_type": "additive", "initial_variance": 0.5},
        },
        "covariates": ["k_el"],
    }
    return input


def test_simwork_saem(sample_nlme_params, obs_data, jinko_model):
    config = Config(
        saem=SaemConfigDict(nb_iter_burnin=1, nb_iter_learning=1, nb_iter_smoothing=1),
        nlme=NlmeConfigDict(nb_chains=1, live_plot=False, progress_bar=False),
    )
    nlme_model = NlmeModel(
        structural_model=jinko_model,
        df=obs_data,
        input_params=sample_nlme_params,
        config=config,
    )
    nlme_model.optimizer.run()
    nlme_model.sample_conditional_distribution(nb_samples=5)
