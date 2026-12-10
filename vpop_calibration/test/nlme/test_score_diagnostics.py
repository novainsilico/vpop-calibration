import pandas as pd
import torch
from pandera.typing import DataFrame

from vpop_calibration.pynlme.data import ObsData
from vpop_calibration.pynlme.diagnostics import ModelDiagnostics
from vpop_calibration.pynlme.model import StatisticalModel
from vpop_calibration.pynlme.params import MixedEffectParameters
from vpop_calibration.structural_model.analytical import StructuralAnalytical
from vpop_calibration.utils import seed_everything


def build_diagnostics(np_rng):
    seed_everything(0)
    input_params = MixedEffectParameters.model_validate(
        {
            "model_intrinsic": {"mi_1": {"initial_value": 2.0}},
            "random_effect_parameters": {
                "pdu_1": {
                    "initial_value": 3.0,
                    "initial_omega": 0.2,
                    "covariate_effects": {"c": {"coef_name": "beta_c", "initial_value": 0.3}},
                },
                "pdu_2": {"initial_value": 5.0, "initial_omega": 0.1},
            },
            "error_model": {
                "out_1": {"error_type": "additive", "initial_variance": 0.5}
            },
        }
    )
    c_values = {"1": 0.0, "2": 1.0, "3": -2.0}
    df = pd.DataFrame(
        [
            {"id": id, "c": c, "output_name": "out_1", "time": time}
            for id, c in c_values.items()
            for time in [0.0, 1.0, 2.0]
        ]
    )
    df["value"] = np_rng.normal(1.0, 1.0, len(df))

    model = StatisticalModel(
        structural_model=StructuralAnalytical(
            equations=lambda mi_1, pdu_1, pdu_2, t: torch.ones_like(t),
            variable_names=["out_1"],
        ),
        dataset=ObsData(DataFrame(df)),
        input_params=input_params,
    )
    # correlation of 0.5 between the two random-effect parameters
    omega = model.omega_pop.clone()
    omega[0, 1] = omega[1, 0] = 0.5 * torch.sqrt(omega[0, 0] * omega[1, 1])
    model.set_current_parameters(model.current_params._replace(omega=omega))

    diagnostics = ModelDiagnostics(model)
    diagnostics.sample_conditional_distribution(nb_samples=5)
    return diagnostics, df, c_values


def test_score_samples_match_analytical_gradient(np_rng):
    """Finite-difference score vs analytical gradient, on the scale SAEM works on.

    log(phi_i1) = beta_1 + beta_c * c_i + eta_i1
    log(phi_i2) = beta_2 + eta_i2
    eta_i ~ N(0, Omega)
    y_ij ~ N(1, sigma^2), j = 1..n_i

    With phi_i fixed:
    log p(y_i, phi_i; theta) = - nb_random_effects / 2 * log(2 pi) - 1/2 * log|Omega|
                               - 1/2 * eta_i^T Omega^-1 eta_i
                               - n_i / 2 * log(2 pi) - n_i / 2 * log(sigma^2)
                               - 1 / (2 sigma^2) * sum_j (y_ij - 1)^2
    """
    diagnostics, df, c_values = build_diagnostics(np_rng)
    model = diagnostics.model

    scores, names = diagnostics.compute_score_samples()
    scores = pd.Series(list(scores.permute(2, 0, 1).cpu()), index=names)

    log_phi = model.convert_etas_to_gaussian_all_patients(
        diagnostics.sampler.total_samples.eta_samples
    ).cpu()
    beta_1, beta_c, beta_2 = model.current_params.beta.cpu()
    omega_inv = torch.linalg.inv(model.current_params.omega.cpu())
    sigma2 = model.current_params.res_var.additive_variance[0].cpu()
    c = torch.tensor([c_values[id] for id in model.patients], dtype=log_phi.dtype)
    nb_obs = torch.tensor(
        [(df["id"] == id).sum() for id in model.patients], dtype=log_phi.dtype
    )
    squared_residuals = torch.tensor(
        [((df.loc[df["id"] == id, "value"] - 1.0) ** 2).sum() for id in model.patients],
        dtype=log_phi.dtype,
    )

    # eta_i = log(phi_i) - (beta_1 + beta_c * c_i, beta_2)
    eta = log_phi - torch.stack([beta_1 + beta_c * c, beta_2.expand_as(c)], dim=-1)
    omega_inv_eta = eta @ omega_inv
    # S_i = Omega^-1 eta_i eta_i^T Omega^-1 - Omega^-1
    S = omega_inv_eta[..., :, None] * omega_inv_eta[..., None, :] - omega_inv

    expected = {
        # d log p / d beta_k = (Omega^-1 eta_i)_k
        "log_pdu_1": omega_inv_eta[..., 0],
        "log_pdu_2": omega_inv_eta[..., 1],
        # d log p / d beta_c = (Omega^-1 eta_i)_1 * c_i
        "beta_c": omega_inv_eta[..., 0] * c,
        # d log p / d Omega_kk = S_i,kk / 2
        "omega_pdu_1": S[..., 0, 0] / 2,
        "omega_pdu_2": S[..., 1, 1] / 2,
        # d log p / d Omega_kl = S_i,kl (Omega_kl and Omega_lk move together)
        "omega_pdu_2_pdu_1": S[..., 1, 0],
        # the predictions do not depend on mi_1: d log p / d log(mi_1) = 0
        "log_mi_1": torch.zeros_like(eta[..., 0]),
        # d log p / d sigma^2 = - n_i / (2 sigma^2) + sum_j (y_ij - 1)^2 / (2 sigma^4)
        "additive_variance_out_1": (
            -nb_obs / (2 * sigma2) + squared_residuals / (2 * sigma2**2)
        ).expand_as(eta[..., 0]),
    }

    assert set(names) == set(expected)
    for name, gradient in expected.items():
        torch.testing.assert_close(scores[name], gradient, rtol=1e-4, atol=1e-6)


def test_mean_hessians_match_analytical_hessian(np_rng):
    """Finite-difference Hessian vs analytical Hessian.

    With A = Omega^-1, X_i the design matrix, eta_i = log(phi_i) - X_i beta and D_k the
    direction in which Omega moves with its k-th parameter (Omega_kl and Omega_lk together):
    d2 log p / d beta d beta       = - X_i^T A X_i
    d2 log p / d beta d Omega_k    = - X_i^T A D_k A eta_i
    d2 log p / d Omega_k d Omega_l = tr(A D_l A D_k) / 2 - eta_i^T A D_k A D_l A eta_i
    d2 log p / d sigma^2 d sigma^2 = n_i / (2 sigma^4) - sum_j (y_ij - 1)^2 / sigma^6
    All the other terms are 0.
    """
    diagnostics, df, _ = build_diagnostics(np_rng)
    model = diagnostics.model

    hessians, names = diagnostics.compute_mean_hessians()
    assert names == [
        "log_pdu_1",
        "beta_c",
        "log_pdu_2",
        "omega_pdu_1",
        "omega_pdu_2_pdu_1",
        "omega_pdu_2",
        "log_mi_1",
        "additive_variance_out_1",
    ]

    log_phi = model.convert_etas_to_gaussian_all_patients(
        diagnostics.sampler.total_samples.eta_samples
    ).cpu()
    design = model.full_design_matrix.cpu()
    omega_inv = torch.linalg.inv(model.current_params.omega.cpu())
    sigma2 = model.current_params.res_var.additive_variance[0].cpu()
    nb_obs = torch.tensor(
        [(df["id"] == id).sum() for id in model.patients], dtype=log_phi.dtype
    )
    squared_residuals = torch.tensor(
        [((df.loc[df["id"] == id, "value"] - 1.0) ** 2).sum() for id in model.patients],
        dtype=log_phi.dtype,
    )

    eta = log_phi - design @ model.current_params.beta.cpu()
    omega_inv_eta = eta @ omega_inv
    omega_directions = [
        torch.tensor(direction, dtype=log_phi.dtype)
        for direction in (
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.0, 1.0], [1.0, 0.0]],
            [[0.0, 0.0], [0.0, 1.0]],
        )
    ]

    expected = torch.zeros(len(model.patients), 8, 8, dtype=log_phi.dtype)
    expected[:, :3, :3] = -design.transpose(-1, -2) @ omega_inv @ design
    for k, direction_k in enumerate(omega_directions):
        beta_omega = -(
            (omega_inv_eta @ direction_k @ omega_inv).unsqueeze(-2) @ design
        ).squeeze(-2)
        expected[:, :3, 3 + k] = expected[:, 3 + k, :3] = beta_omega.mean(dim=0)
        for j, direction_l in enumerate(omega_directions):
            omega_omega = torch.trace(
                omega_inv @ direction_l @ omega_inv @ direction_k
            ) / 2 - (
                (omega_inv_eta @ direction_k @ omega_inv @ direction_l) * omega_inv_eta
            ).sum(dim=-1)
            expected[:, 3 + k, 3 + j] = omega_omega.mean(dim=0)
    expected[:, 7, 7] = nb_obs / (2 * sigma2**2) - squared_residuals / sigma2**3

    torch.testing.assert_close(hessians.cpu(), expected, rtol=1e-4, atol=1e-4)
