import numpy as np
import pandas as pd
import pytest
import torch
from deepdiff import DeepDiff

import vpop_calibration.saem.optimizer as saem_optimizer
from vpop_calibration.api import (
    Config,
    NlmeConfigDict,
    NlmeModel,
    SaemConfigDict,
    StructuralAnalytical,
)

NB_PATIENTS = 50
MEASUREMENT_TIMES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
FOLLOW_UP = 8.0
MEDIAN_LEVEL = 1.0
OMEGA_LEVEL = 0.25
SHAPE = 1.5
SCALE = 10.0
ALPHA = 1.0
NOISE_VARIANCE = 0.04


@pytest.fixture
def obs_data(np_rng) -> pd.DataFrame:
    level = MEDIAN_LEVEL * np.exp(np_rng.normal(0.0, np.sqrt(OMEGA_LEVEL), NB_PATIENTS))
    death_time = SCALE * (
        -np.log(np_rng.uniform(size=NB_PATIENTS)) / np.exp(ALPHA * level)
    ) ** (1 / SHAPE)
    died = death_time <= FOLLOW_UP
    patients = pd.DataFrame(
        {
            "id": [f"patient-{i:03d}" for i in range(NB_PATIENTS)],
            "level": level,
            "event_time": np.where(died, death_time, FOLLOW_UP),
            "event_status": died,
        }
    )
    df = patients.merge(pd.DataFrame({"time": MEASUREMENT_TIMES}), how="cross")
    df = df[df["time"] <= df["event_time"]]
    df["value"] = df["level"] + np_rng.normal(0.0, np.sqrt(NOISE_VARIANCE), df.shape[0])
    df["output_name"] = "y"
    df["protocol_arm"] = "identity"
    df["hazard_name"] = "hz"
    return df.drop(columns="level")


@pytest.fixture
def struct_model() -> StructuralAnalytical:
    def equations(level, shape, scale, alpha, t):
        y = level + torch.zeros_like(t)
        log_hz = (
            torch.log(shape / scale)
            + (shape - 1) * torch.log(t / scale)
            + alpha * level
        )
        cumulative_hz = (t / scale) ** shape * torch.exp(alpha * level)
        return torch.cat((y, log_hz, cumulative_hz), dim=-1)

    return StructuralAnalytical(equations, ["y", "log_hz", "cumulative_hz"])


@pytest.fixture
def model_params() -> dict:
    return {
        "model_intrinsic": {
            "shape": {"initial_value": 1.0, "constraint": {"low": 0.0}},
            "scale": {"initial_value": 5.0, "constraint": {"low": 0.0}},
        },
        "random_effect_parameters": {
            "level": {"initial_value": 2.0, "initial_omega": 1.0}
        },
        "error_model": {"y": {"error_type": "additive", "initial_variance": 1.0}},
        "time_to_event": {
            "hazard_name": "hz",
            "coefficients": {"alpha": {"initial_value": 0.0}},
        },
    }


@pytest.mark.golden_test("stored_results/test_joint_model.yml")
def test_joint_model_golden(
    obs_data, struct_model, model_params, monkeypatch, golden, request
):
    monkeypatch.setattr(saem_optimizer, "smoke_test", False)
    config = Config(
        seed=2026,
        nlme=NlmeConfigDict(nb_chains=1, live_plot=False, progress_bar=False),
        saem=SaemConfigDict(
            nb_iter_burnin=12,
            nb_iter_learning=108,
            nb_iter_smoothing=80,
            live_plot=False,
            progress_bars=False,
            logging=False,
        ),
    )
    nlme_model = NlmeModel(
        structural_model=struct_model,
        df=obs_data,
        input_params=model_params,
        config=config,
    )
    nlme_model.optimizer.run()
    nlme_model.sample_conditional_distribution()

    actual = nlme_model.get_state_dict()
    expected = golden.out["output"]

    if request.config.getoption("--update-goldens"):
        assert actual == expected
    else:
        diff = DeepDiff(
            actual,
            expected,
            ignore_type_in_groups=[(tuple, list), (float, np.float64)],
            math_epsilon=1e-14,
            ignore_nan_inequality=True,
        )
        assert diff == {}
