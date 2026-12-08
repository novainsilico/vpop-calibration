import numpy as np
import pandas as pd
import pytest
import torch
from scipy.optimize import minimize

import vpop_calibration.saem.optimizer as saem_optimizer
from vpop_calibration.api import (
    Config,
    NlmeConfigDict,
    NlmeModel,
    SaemConfigDict,
    StructuralAnalytical,
)
from vpop_calibration.pynlme.plot import kaplan_meier

NB_PATIENTS = 200
MEASUREMENT_TIMES = [1.0, 2.0, 3.0, 4.0, 5.0]
FOLLOW_UP = 8.0
MEDIAN_LEVEL = 1.0
OMEGA_LEVEL = 0.25
SHAPE = 1.5
SCALE = 10.0
ALPHA = 1.0
NOISE_VARIANCE = 0.04


@pytest.fixture
def simulated_patients(np_rng) -> pd.DataFrame:
    level = MEDIAN_LEVEL * np.exp(np_rng.normal(0.0, np.sqrt(OMEGA_LEVEL), NB_PATIENTS))
    death_time = SCALE * (
        -np.log(np_rng.uniform(size=NB_PATIENTS)) / np.exp(ALPHA * level)
    ) ** (1 / SHAPE)
    died = death_time <= FOLLOW_UP
    return pd.DataFrame(
        {
            "id": [f"patient-{i:03d}" for i in range(NB_PATIENTS)],
            "level": level,
            "event_time": np.where(died, death_time, FOLLOW_UP),
            "event_status": died,
        }
    )


@pytest.fixture
def obs_data(simulated_patients, np_rng) -> pd.DataFrame:
    df = simulated_patients.merge(
        pd.DataFrame({"time": MEASUREMENT_TIMES}), how="cross"
    )
    df["measurement_error"] = np_rng.normal(0.0, np.sqrt(NOISE_VARIANCE), df.shape[0])
    df["value"] = df["level"] + df["measurement_error"]
    df["output_name"] = "y"
    df["protocol_arm"] = "identity"
    df["hazard_name"] = "hz"
    return df


@pytest.fixture
def hazard_maximum_likelihood(simulated_patients) -> dict:
    level = simulated_patients["level"].to_numpy()
    event_time = simulated_patients["event_time"].to_numpy()
    died = simulated_patients["event_status"].to_numpy()

    def negative_log_likelihood(theta):
        shape, scale, alpha = np.exp(theta[0]), np.exp(theta[1]), theta[2]
        log_hazard = (
            np.log(shape / scale)
            + (shape - 1) * np.log(event_time / scale)
            + alpha * level
        )
        cumulative_hazard = (event_time / scale) ** shape * np.exp(alpha * level)
        return -(np.where(died, log_hazard, 0.0) - cumulative_hazard).sum()

    fit = minimize(
        negative_log_likelihood,
        [0.0, np.log(5.0), 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-8, "maxfev": 5000},
    )
    assert fit.success
    return {"shape": np.exp(fit.x[0]), "scale": np.exp(fit.x[1]), "alpha": fit.x[2]}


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


@pytest.fixture
def recovery_config() -> Config:
    return Config(
        seed=2026,
        nlme=NlmeConfigDict(nb_chains=1, live_plot=False, progress_bar=False),
        saem=SaemConfigDict(
            nb_iter_burnin=30,
            nb_iter_learning=270,
            nb_iter_smoothing=200,
            live_plot=False,
            progress_bars=False,
            logging=False,
        ),
    )


def test_analytical_joint_model_recovery(
    obs_data,
    hazard_maximum_likelihood,
    struct_model,
    model_params,
    recovery_config,
    monkeypatch,
):
    monkeypatch.setattr(saem_optimizer, "smoke_test", False)

    nlme_model = NlmeModel(
        structural_model=struct_model,
        df=obs_data[
            [
                "id",
                "time",
                "protocol_arm",
                "output_name",
                "value",
                "event_time",
                "event_status",
                "hazard_name",
            ]
        ],
        input_params=model_params,
        config=recovery_config,
    )
    nlme_model.optimizer.run()
    estimates = nlme_model.optimizer.history.iloc[-1]

    np.testing.assert_allclose(
        np.exp(estimates["shape"]), hazard_maximum_likelihood["shape"], rtol=0.05
    )
    np.testing.assert_allclose(
        np.exp(estimates["scale"]), hazard_maximum_likelihood["scale"], rtol=0.05
    )
    np.testing.assert_allclose(
        estimates["alpha"], hazard_maximum_likelihood["alpha"], rtol=0.05
    )

    log_level = np.log(obs_data.drop_duplicates("id")["level"])
    np.testing.assert_allclose(estimates["mu_level"], log_level.mean(), atol=0.05)
    np.testing.assert_allclose(
        estimates["omega_level"], log_level.var(ddof=1), rtol=0.1
    )
    np.testing.assert_allclose(
        estimates["variance_y"], obs_data["measurement_error"].var(ddof=1), rtol=0.1
    )

    nlme_model.sample_conditional_distribution(nb_samples=10)
    nlme_model.plot.predicted_vs_observed_survival()
    predicted_survival = nlme_model.diagnostics.predicted_survival
    patients = obs_data.drop_duplicates("id")
    km_times, km_survival = kaplan_meier(
        patients["event_time"].to_numpy(), patients["event_status"].to_numpy()
    )
    observed_survival = km_survival[
        np.searchsorted(km_times, predicted_survival["time"], side="right") - 1
    ]
    np.testing.assert_allclose(
        predicted_survival["median"], observed_survival, atol=0.1
    )


def test_kaplan_meier_with_censoring():
    durations = np.array([5.0, 5.0, 7.0, 9.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0])
    died = np.array([True, True, False, True] + [False] * 6)
    times, survival = kaplan_meier(durations, died)
    np.testing.assert_allclose(times, [0.0, 5.0, 9.0, 12.0])
    np.testing.assert_allclose(survival, [1.0, 0.8, 0.8 * 6 / 7, 0.8 * 6 / 7])
