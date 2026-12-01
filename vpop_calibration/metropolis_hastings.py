import torch
from typing import NamedTuple, Any
import numpy as np

from vpop_calibration.pynlme.model import StatisticalModel
from vpop_calibration.config import device, default_dtype


class MetropolisHastingsState(NamedTuple):
    etas: torch.Tensor
    gaussian_params: torch.Tensor
    prediction: torch.Tensor
    log_prob: torch.Tensor
    step_size: float
    complete_likelihood: torch.Tensor

    def get_state_dict(self) -> dict[str, Any]:
        state_dict = {}
        for tens in [
            "etas",
            "gaussian_params",
            "prediction",
            "log_prob",
            "complete_likelihood",
        ]:
            state_dict.update(
                {tens: getattr(self, tens).detach().cpu().numpy().tolist()}
            )
        state_dict.update({"step_size": self.step_size})
        return state_dict

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, Any]) -> "MetropolisHastingsState":
        inputs_dict = {}
        for tens in [
            "etas",
            "gaussian_params",
            "prediction",
            "log_prob",
            "complete_likelihood",
        ]:
            inputs_dict.update(
                {
                    tens: torch.as_tensor(
                        state_dict[tens], device=device, dtype=default_dtype
                    )
                }
            )
        inputs_dict.update({"step_size": state_dict["step_size"]})

        return cls(**inputs_dict)

    def __eq__(self, other) -> bool:
        compared_attributes = [
            "etas",
            "gaussian_params",
            "prediction",
            "log_prob",
            "complete_likelihood",
        ]

        for elem in compared_attributes:
            torch.testing.assert_close(
                getattr(self, elem), getattr(other, elem), equal_nan=True
            )
        return True


def mh_step(
    nlme_model: StatisticalModel,
    previous_state: MetropolisHastingsState,
    learning_rate: float,
    target_acceptance_rate: float = 0.234,
    verbose: bool = False,
) -> MetropolisHastingsState:
    """Perform one step of a Metropolis-Hastings transition kernel

    Args:
        nlme_model (StatisticalModel): The non-linear mixed effects model to use to compute the likelihoods
        previous_state (MetropolisHastingsState): Tuple containing the information from the previous step of Metropolis-Hastings
        target_acceptance_rate (float, optional): Target for the MCMC acceptance rate. Defaults to 0.234 [1]
        verbose (bool, optional): If true, print debug information to the console

        [1] Sherlock C. Optimal Scaling of the Random Walk Metropolis: General Criteria for the 0.234 Acceptance Rule. Journal of Applied Probability. 2013;50(1):1-15. doi:10.1239/jap/1363784420

    Returns:
        MetropolisHastingsState: the algorithm state to use for next iteration
    """
    nb_chains = previous_state.etas.shape[0]
    # previous_state.etas has shape (nb_chains, nb_patients, nb_random_effects)
    # omega_pop_lower_chol is the lower triangular matrix of the cholesky decomposition
    # it has shape (nb_random_effects, nb_random_effects)
    # Because, for a given chain and patient, the etas is a ROW vector,
    # so to get correlated vectors with covariance LL^T, what we want here is eta @ L^T , NOT eta @ L
    proposal_noise = (
        torch.randn_like(previous_state.etas, device=device)
        @ nlme_model.omega_pop_lower_chol.T
    )
    proposal_etas = previous_state.etas + previous_state.step_size * proposal_noise
    # Compute their log posterior likelihood
    # This is the computation-heavy step:
    proposal = nlme_model.log_posterior_etas_all_patients(proposal_etas)
    proposal_log_prob = proposal.log_posterior

    assert proposal_log_prob.shape == previous_state.log_prob.shape

    # Define acceptance masks
    deltas: torch.Tensor = proposal_log_prob - previous_state.log_prob
    log_u: torch.Tensor = torch.log(torch.rand_like(deltas, device=device))
    accept_mask: torch.Tensor = log_u < deltas
    assert accept_mask.shape == (nb_chains, nlme_model.nb_patients)
    # Create a mask for parameters: last dimension of size nb of random-effect parameters
    accept_mask_parameters = accept_mask.unsqueeze(-1).expand(
        -1, -1, previous_state.etas.shape[-1]
    )
    # Create a mask for predictions, mapping patients index to row index in the predictions
    accept_mask_predictions = accept_mask.index_select(
        1, nlme_model.data.full_obs.obs_index.id.index_values
    )
    # Accept the different variables using the masks
    new_etas = torch.where(
        accept_mask_parameters, proposal_etas, previous_state.etas
    ).to(device)
    new_gaussian_params = torch.where(
        accept_mask_parameters, proposal.gaussian_params, previous_state.gaussian_params
    ).to(device)
    new_log_prob = torch.where(
        accept_mask, proposal_log_prob, previous_state.log_prob
    ).to(device)
    # Compute the complete likelihood by averaging over chains and summing over patients
    new_complete_likelihood = -2 * new_log_prob.mean(dim=0).sum(dim=0)
    new_pred = torch.where(
        accept_mask_predictions, proposal.predictions, previous_state.prediction
    ).to(device)
    new_acceptance_rate: float = accept_mask.cpu().double().mean().mean().item()
    if verbose:
        print(f"  Acceptance rate: {new_acceptance_rate:.2f}")
    new_step_size: float = previous_state.step_size * np.exp(
        learning_rate * (new_acceptance_rate - target_acceptance_rate)
    )

    new_state = MetropolisHastingsState(
        etas=new_etas,
        gaussian_params=new_gaussian_params,
        prediction=new_pred,
        log_prob=new_log_prob,
        step_size=new_step_size,
        complete_likelihood=new_complete_likelihood,
    )

    return new_state


def refresh_mh_state(
    nlme_model: StatisticalModel,
    current_state: MetropolisHastingsState,
) -> MetropolisHastingsState:
    """Recenter random effects and refresh cached values after an SAEM M-step.

    Preserve the sampled individual Gaussian parameters ``psi`` by recomputing
    ``etas = psi - X @ beta`` using the updated population coefficients. Then
    reevaluate predictions and log probabilities under the current model, so
    the next Metropolis-Hastings transition compares both states under the
    same population parameters.

    Call after all population-parameter updates and before constructing the
    iteration summary or starting the next E-step. No refresh is needed during
    burn-in, when population parameters remain fixed. This helper performs no
    sampling or acceptance decision and preserves the proposal step size.

    Args:
        nlme_model: Statistical model with all M-step updates already applied.
        current_state: State from the preceding E-step. Its ``gaussian_params``
            have shape ``(nb_chains, nb_patients, nb_random_effects)`` and are retained as
            the individual samples to carry into the next iteration.

    Returns:
        A new state with recentered etas and reevaluated Gaussian parameters,
        predictions, and log probabilities. ``complete_likelihood`` is rebuilt
        as minus twice the log probabilities averaged over chains and summed
        over patients. The supplied state is not modified; assign the returned
        state back to the optimizer.
    """
    new_mu = nlme_model.full_design_matrix @ nlme_model.population_betas
    new_etas = current_state.gaussian_params - new_mu.unsqueeze(0)
    proposal = nlme_model.log_posterior_etas_all_patients(new_etas)

    return MetropolisHastingsState(
        etas=new_etas,
        gaussian_params=proposal.gaussian_params,
        prediction=proposal.predictions,
        log_prob=proposal.log_posterior,
        step_size=current_state.step_size,
        complete_likelihood=-2 * proposal.log_posterior.mean(dim=0).sum(dim=0),
    )
