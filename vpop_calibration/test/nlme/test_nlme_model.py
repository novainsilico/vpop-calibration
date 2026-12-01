import pytest
import pandas as pd
import numpy as np
from pandera.typing import DataFrame
import torch
import math

from torch.testing import assert_close

from vpop_calibration.pynlme.data import ObsData
from vpop_calibration.pynlme.params import MixedEffectParameters
from vpop_calibration.pynlme.model import StatisticalModel
from vpop_calibration.structural_model.base import StructuralModel
from vpop_calibration.structural_model.analytical import StructuralAnalytical
from vpop_calibration.pynlme.residuals import ResidualErrorEstimates


@pytest.fixture
def sample_nlme_params() -> MixedEffectParameters:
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
        },
        "covariates": ["pdk_1"],
    }
    return MixedEffectParameters.model_validate(input)


@pytest.fixture(scope="function")
def obs_data(np_rng) -> ObsData:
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
    data = ObsData(DataFrame(df))
    return data


@pytest.fixture
def struct_model() -> StructuralModel:
    def equations(mi_1, pdu_1, pdu_2, pdk_1, t, protocol_ovr_1):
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
    return struct_model


def test_nlme_init(sample_nlme_params, obs_data, struct_model, tmp_path):
    nlme_model = StatisticalModel(
        structural_model=struct_model, dataset=obs_data, input_params=sample_nlme_params
    )
    assert nlme_model.descriptors == ["pdk_1", "pdu_1", "pdu_2", "mi_1"]

    # Ensure the initial omega matrix is diagonal with correct values
    assert_close(
        nlme_model.omega_pop,
        torch.diag(
            torch.as_tensor(
                [
                    sample_nlme_params.random_effect_parameters["pdu_1"].initial_omega,
                    sample_nlme_params.random_effect_parameters["pdu_2"].initial_omega,
                ]
            )
        ),
    )

    # Ensure the etas distribution is properly initiated
    assert nlme_model.eta_distribution.event_shape == torch.Size([nlme_model.nb_random_effects])

    # Ensure the residual error tensor is properly initialized
    assert_close(
        nlme_model.residual_var,
        ResidualErrorEstimates(
            additive_variance=torch.as_tensor(
                [sample_nlme_params.error_model["out_1"].initial_variance, 0.0]
            ),
            proportional_variance=torch.as_tensor(
                [0.0, sample_nlme_params.error_model["out_2"].initial_variance]
            ),
            additive_output=torch.as_tensor([True, False]),
            proportional_output=torch.as_tensor([False, True]),
        ),
    )

    # Ensure the design matrices are properly initialized
    p1_foo = obs_data.patients_df.loc[obs_data.patients_df["id"] == "p1", "foo"].iloc[0]
    expected_design_matrix_p1 = torch.as_tensor(
        [[1.0, p1_foo, 0.0, 0.0], [0.0, 0.0, 1.0, p1_foo]]
    )
    assert_close(nlme_model.design_matrices["p1"], expected_design_matrix_p1)

    p2_foo = obs_data.patients_df.loc[obs_data.patients_df["id"] == "p2", "foo"].iloc[0]
    expected_design_matrix_p2 = torch.as_tensor(
        [[1.0, p2_foo, 0.0, 0.0], [0.0, 0.0, 1.0, p2_foo]]
    )
    assert_close(nlme_model.design_matrices["p2"], expected_design_matrix_p2)

    # Ensure full design matrix is properly stacked
    assert_close(
        nlme_model.full_design_matrix,
        torch.stack((expected_design_matrix_p1, expected_design_matrix_p2)),
    )

    # Ensure covariates are properly loaded
    p1_covariate = obs_data.patients_df.loc[obs_data.patients_df["id"] == "p1", "pdk_1"].iloc[
        0
    ]
    assert_close(nlme_model.data.patients_covariates["p1"], torch.tensor([[p1_covariate]]))

    p2_covariate = obs_data.patients_df.loc[obs_data.patients_df["id"] == "p2", "pdk_1"].iloc[
        0
    ]
    assert_close(
        nlme_model.data.patients_covariates["p1"], torch.tensor([[p2_covariate]]), check_dtype=False
    )
    assert_close(nlme_model.data.patients_covariates_full, torch.tensor([[p1_covariate], [p2_covariate]]))


def test_nlme_covariate_as_input_and_effect(np_rng):
    """A covariate used both as a structural model input and in a covariate effect feeds both the
    structural model inputs and the design matrix."""
    params = MixedEffectParameters.model_validate(
        {
            "random_effect_parameters": {
                "pdu_1": {
                    "initial_value": 10.0,
                    "initial_omega": 0.1,
                    "covariate_effects": {"wt": {"coef_name": "coef_wt_pdu1", "initial_value": 0.5}},
                },
            },
            "error_model": {
                "out_1": {"error_type": "additive", "initial_variance": 0.1},
            },
            "covariates": ["wt"],
        }
    )
    df = pd.DataFrame({"id": ["p1", "p2"], "wt": [60.0, 80.0]})
    df = df.merge(pd.DataFrame({"output_name": ["out_1"]}), how="cross")
    df = df.merge(pd.DataFrame({"time": np.arange(0, 3.0, 1.0)}), how="cross")
    df["value"] = np.abs(np_rng.normal(0, 1, df.shape[0]))
    data = ObsData(DataFrame(df))

    def equations(pdu_1, wt, t):
        return pdu_1 * wt * torch.ones_like(t)

    struct_model = StructuralAnalytical(equations=equations, variable_names=["out_1"])
    nlme_model = StatisticalModel(
        structural_model=struct_model, dataset=data, input_params=params
    )

    assert nlme_model.descriptors == ["wt", "pdu_1"]
    assert_close(
        nlme_model.data.patients_covariates_full,
        torch.tensor([[60.0], [80.0]]),
        check_dtype=False,
    )
    assert_close(
        nlme_model.full_design_matrix,
        torch.tensor([[[1.0, 60.0]], [[1.0, 80.0]]]),
        check_dtype=False,
    )


def test_nlme_simulate(sample_nlme_params, obs_data, struct_model):
    nlme_model = StatisticalModel(
        structural_model=struct_model, dataset=obs_data, input_params=sample_nlme_params
    )
    nb_samples = 1
    etas = nlme_model.sample_etas(nb_samples)
    # nullify etas to test the proper random-effect parameter and MI transformation
    etas = torch.zeros_like(etas)
    assert etas.shape == (nb_samples, nlme_model.nb_patients, nlme_model.nb_random_effects)

    psi = nlme_model.convert_etas_to_gaussian_all_patients(etas)
    assert psi.shape == (nb_samples, nlme_model.nb_patients, nlme_model.nb_random_effects)

    phi = nlme_model.convert_gaussian_to_physical(
        psi=psi, log_mi=nlme_model.log_mi, surv_coeffs=nlme_model.surv_coeffs
    )

    # Ensure the parameter converted back to physical space are actually equal to the initial values: this is only valid for patient 1 as it has a foo covariate = 0.
    pdu_1_init = sample_nlme_params.random_effect_parameters["pdu_1"].initial_value
    pdu_2_init = sample_nlme_params.random_effect_parameters["pdu_2"].initial_value
    mi_1_init = sample_nlme_params.model_intrinsic["mi_1"].initial_value
    assert phi[0, 0, 0].item() == pytest.approx(pdu_1_init)
    assert phi[0, 0, 1].item() == pytest.approx(pdu_2_init)
    assert phi[0, 0, 2].item() == pytest.approx(mi_1_init)

    theta = nlme_model.convert_physical_to_thetas_all_patients(phi)

    # Check convert_etas_to_thetas is the same as
    # convert_etas_to_gaussian_all_patients . convert_gaussian_to_physical . convert_physical_to_thetas_all_patients
    theta_from_etas = nlme_model.convert_etas_to_thetas(etas=etas)
    assert_close(theta, theta_from_etas)
    # Double check the thetas are properly assembled and correspond to the initial values for patient 1 (0 random effect, 0 covariate effect)
    p1_covariate = obs_data.patients_df.loc[obs_data.patients_df["id"] == "p1", "pdk_1"].iloc[
        0
    ]
    assert_close(
        theta[0, 0, :],
        torch.tensor([p1_covariate, pdu_1_init, pdu_2_init, mi_1_init]),
        check_dtype=False,
    )

    model_inputs = nlme_model.convert_thetas_to_model_parameters_all_patients(theta)

    outs = nlme_model.predict_all_patients(model_inputs)
    assert outs[0].shape == (nb_samples, nlme_model.data.nb_total_observations)


def test_log_prior(sample_nlme_params, obs_data, struct_model):
    nlme_model = StatisticalModel(
        structural_model=struct_model, dataset=obs_data, input_params=sample_nlme_params
    )
    nb_samples = 1
    etas = nlme_model.sample_etas(nb_samples)
    etas = torch.zeros_like(etas)
    # Test the log prior function for etas
    log_prior_etas = nlme_model.log_prior_etas(etas)
    # Omega is diagonal, computing its determinant is straightforward
    omega_det = (
        sample_nlme_params.random_effect_parameters["pdu_1"].initial_omega
        * sample_nlme_params.random_effect_parameters["pdu_2"].initial_omega
    )
    k = nlme_model.nb_random_effects
    # Analytical formula for the log probability with samples all = 0
    expected_log_prior = -0.5 * (k * np.log(2 * math.pi) + np.log(omega_det))
    assert_close(
        log_prior_etas,
        torch.tensor(expected_log_prior).expand(nb_samples, nlme_model.nb_patients),
    )


def test_log_posterior(sample_nlme_params, obs_data, struct_model):
    nlme_model = StatisticalModel(
        structural_model=struct_model, dataset=obs_data, input_params=sample_nlme_params
    )
    nb_samples = 1
    etas = nlme_model.sample_etas(nb_samples)
    etas = torch.zeros_like(etas)
    # Test the log prior function for etas
    predictions = nlme_model.log_posterior_etas_all_patients(etas)
    assert predictions.log_posterior.shape == (nb_samples, nlme_model.nb_patients)
    # No analytical value here :sadface:, if someone has the courage to write it feel free


def test_state_dict(sample_nlme_params, obs_data, struct_model):
    nlme_model = StatisticalModel(
        structural_model=struct_model, dataset=obs_data, input_params=sample_nlme_params
    )
    state_dict = nlme_model.get_state_dict()

    new_nlme_model = StatisticalModel.from_state_dict(
        state_dict=state_dict, dataset=obs_data, structural_model=struct_model
    )

    assert nlme_model.current_params == new_nlme_model.current_params


def structural_model(offset, gain, t):
    return offset + gain + 0 * t


def test_patient_ids_ordered():
    obs = ObsData(
        pd.DataFrame(
            {
                "id": ["a", "b"],
                "output_name": ["y", "y"],
                "time": [0.0, 0.0],
                "value": [21.0, 11.0],
                "offset": [10.0, 20.0],
            }
        )
    )
    params = MixedEffectParameters(
        random_effect_parameters={"gain": {"initial_value": 1.0, "initial_omega": 0.1}},
        covariates=["offset"],
        error_model={"y": {"error_type": "additive", "initial_variance": 1.0}},
    )
    model = StatisticalModel(
        StructuralAnalytical(equations=structural_model, variable_names=["y"]),
        obs,
        params,
    )
    # model patients are sorted by lexicographic order
    assert model.patients == ["a", "b"]

    # batched predictions use the observation-row order
    batched = model.log_posterior_etas_all_patients(torch.zeros(1, 2, 1))
    assert batched.predictions.tolist() == [
        [
            structural_model(offset=10, gain=1, t=0),  # patient "a"
            structural_model(offset=20, gain=1, t=0),  # patient "b"
        ]
    ], "batched predictions must be ordered by observation row"


def test_patient_ids_unordered():
    obs = ObsData(
        pd.DataFrame(
            {
                "id": ["b", "a"],
                "output_name": ["y", "y"],
                "time": [0.0, 0.0],
                "value": [21.0, 11.0],
                "offset": [20.0, 10.0],
            }
        )
    )
    params = MixedEffectParameters(
        random_effect_parameters={"gain": {"initial_value": 1.0, "initial_omega": 0.1}},
        covariates=["offset"],
        error_model={"y": {"error_type": "additive", "initial_variance": 1.0}},
    )
    model = StatisticalModel(
        StructuralAnalytical(equations=structural_model, variable_names=["y"]),
        obs,
        params,
    )
    # model patients are sorted by lexicographic order
    assert model.patients == ["a", "b"]

    # batched predictions use the observation-row order
    batched = model.log_posterior_etas_all_patients(torch.zeros(1, 2, 1))
    assert batched.predictions.tolist() == [
        [
            structural_model(offset=20, gain=1, t=0),  # patient "b"
            structural_model(offset=10, gain=1, t=0),  # patient "a"
        ]
    ], "batched predictions must be ordered by observation row"
