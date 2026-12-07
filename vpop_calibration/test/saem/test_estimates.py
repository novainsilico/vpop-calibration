from vpop_calibration.saem.estimates import PopEstimates, IterSummary
from vpop_calibration.pynlme.residuals import ResidualErrorEstimates

import torch


def test_iter_summary():
    beta = torch.tensor([0.0, 0.0, 0.0])
    omega = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    beta_names = ["pdu_1", "cov_1", "pdu_2"]
    random_effect_names = ["pdu_1", "pdu_2"]
    mi = torch.tensor([0.0])
    mi_names = ["mi_1"]
    cov_coeff_names = ["cov_1"]
    residual_variance = ResidualErrorEstimates(
        additive_variance=torch.tensor([1.0, 0.0]),
        proportional_variance=torch.tensor([0.0, 1.0]),
        additive_output=torch.tensor([True, False]),
        proportional_output=torch.tensor([False, True]),
    )
    output_names = ["out_1", "out_2"]

    pop_estimates = PopEstimates(
        beta=beta,
        omega=omega,
        model_intrinsic=mi,
        residual_variance=residual_variance,
        ebe=torch.tensor([0.0]),
        complete_likelihood=torch.tensor([0.0]),
        fixed_effects_loss=torch.tensor([0.0]),
        surv_coeffs=torch.tensor([]),
    )

    _summary = IterSummary.from_pop_estimates(
        iteration=0,
        estimates=pop_estimates,
        beta_names=beta_names,
        random_effect_names=random_effect_names,
        covariate_coeff_names=cov_coeff_names,
        mi_names=mi_names,
        output_names=output_names,
        surv_coeffs_names=[],
    )


def test_state_dict():
    beta = torch.tensor([0.0, 0.0, 0.0])
    omega = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    mi = torch.tensor([0.0])
    residual_variance = ResidualErrorEstimates(
        additive_variance=torch.tensor([1.0, 0.0]),
        proportional_variance=torch.tensor([0.0, 1.0]),
        additive_output=torch.tensor([True, False]),
        proportional_output=torch.tensor([False, True]),
    )

    pop_estimates = PopEstimates(
        beta=beta,
        omega=omega,
        model_intrinsic=mi,
        residual_variance=residual_variance,
        ebe=torch.tensor([0.0]),
        complete_likelihood=torch.tensor([0.0]),
        fixed_effects_loss=torch.tensor([0.0]),
        surv_coeffs=torch.tensor([0.0]),
    )

    state_dict = pop_estimates.get_state_dict()
    new_estimates = PopEstimates.from_state_dict(state_dict)

    assert pop_estimates == new_estimates
