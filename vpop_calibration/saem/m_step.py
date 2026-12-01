import torch
from typing import NamedTuple, Any


from vpop_calibration.saem.utils import stochastic_approximation, clamp_eigen_values
from vpop_calibration.config import device, default_dtype


class MStepProposal(NamedTuple):
    beta: torch.Tensor
    omega: torch.Tensor


class MStepState:
    """Sufficient statistics of the gaussian parameters and the M-step for beta and Omega.

    beta is the generalized least squares estimate weighted by the current Omega, so that
    covariate coefficients account for the correlations between parameters.
    """

    def __init__(
        self,
        design_matrix: torch.Tensor,
        nb_chains: int,
        nb_patients: int,
        nb_random_effects: int,
    ):
        self.X = design_matrix
        self.nb_chains = nb_chains
        self.nb_patients = nb_patients
        self.nb_random_effects = nb_random_effects

    @classmethod
    def from_init_gaussian_params(
        cls,
        design_matrix: torch.Tensor,
        nb_chains: int,
        nb_patients: int,
        nb_random_effects: int,
        init_gaussian_params: torch.Tensor,
    ) -> "MStepState":
        instance = cls(
            design_matrix=design_matrix,
            nb_chains=nb_chains,
            nb_patients=nb_patients,
            nb_random_effects=nb_random_effects,
        )

        assert init_gaussian_params.shape == (
            instance.nb_chains,
            instance.nb_patients,
            instance.nb_random_effects,
        )
        instance.mean_gaussian_params = instance.compute_mean_gaussian_params(
            init_gaussian_params
        )
        instance.second_moment_gaussian = instance.compute_second_moment_gaussian(
            init_gaussian_params
        )
        return instance

    def get_state_dict(self) -> dict[str, Any]:
        return {
            "design_matrix": self.X.detach().cpu().numpy().tolist(),
            "nb_chains": self.nb_chains,
            "nb_patients": self.nb_patients,
            "nb_random_effects": self.nb_random_effects,
            "mean_gaussian_params": self.mean_gaussian_params.detach()
            .cpu()
            .numpy()
            .tolist(),
            "second_moment_gaussian": self.second_moment_gaussian.detach()
            .cpu()
            .numpy()
            .tolist(),
        }

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, Any]) -> "MStepState":
        instance = cls(
            design_matrix=torch.as_tensor(
                state_dict["design_matrix"], device=device, dtype=default_dtype
            ),
            nb_chains=state_dict["nb_chains"],
            nb_patients=state_dict["nb_patients"],
            nb_random_effects=state_dict["nb_random_effects"],
        )
        # State dicts saved before the GLS M-step stored `cross_product` and `outer_product`,
        # which have different shapes and meanings: they fail here with a KeyError.
        instance.mean_gaussian_params = torch.as_tensor(
            state_dict["mean_gaussian_params"], device=device, dtype=default_dtype
        )
        instance.second_moment_gaussian = torch.as_tensor(
            state_dict["second_moment_gaussian"], device=device, dtype=default_dtype
        )

        return instance

    def __eq__(self, other) -> bool:
        compared_attributes = [
            "mean_gaussian_params",
            "second_moment_gaussian",
            "X",
        ]

        for elem in compared_attributes:
            torch.testing.assert_close(getattr(self, elem), getattr(other, elem))
        return True

    def compute_mean_gaussian_params(
        self, gaussian_params: torch.Tensor
    ) -> torch.Tensor:
        """Per-patient mean over chains, shape (nb_patients, nb_random_effects). It stays per patient
        because the design matrix differs between patients."""
        return gaussian_params.mean(dim=0)

    def compute_second_moment_gaussian(
        self, gaussian_params: torch.Tensor
    ) -> torch.Tensor:
        """Sum over patients of psi_i @ psi_i^T, averaged over chains, shape (nb_random_effects, nb_random_effects)."""
        return (
            (gaussian_params.unsqueeze(-1) @ gaussian_params.unsqueeze(-2))
            .sum(dim=1)
            .mean(dim=0)
        )

    def update(
        self,
        new_gaussian_params: torch.Tensor,
        learning_rate: float,
        omega: torch.Tensor,
    ) -> MStepProposal:
        """Update the sufficient statistics with stochastic approximation, then propose new
        estimates for beta and Omega.

        beta = (sum_i X_i^T Omega^-1 X_i)^-1 (sum_i X_i^T Omega^-1 E[psi_i])
        Omega = 1/N sum_i E[(psi_i - mu_i)(psi_i - mu_i)^T], with mu_i = X_i beta

        beta depends on Omega, so the current Omega is used (one ECM step) rather than
        solving for both jointly.
        """
        assert new_gaussian_params.shape == (
            self.nb_chains,
            self.nb_patients,
            self.nb_random_effects,
        )

        self.mean_gaussian_params = stochastic_approximation(
            previous=self.mean_gaussian_params,
            new=self.compute_mean_gaussian_params(new_gaussian_params),
            learning_rate=learning_rate,
        )
        self.second_moment_gaussian = stochastic_approximation(
            previous=self.second_moment_gaussian,
            new=self.compute_second_moment_gaussian(new_gaussian_params),
            learning_rate=learning_rate,
        )

        # Omega^-1 X_i, through the Cholesky factor rather than an explicit inverse.
        # Omega is symmetric, so X_i^T Omega^-1 = (Omega^-1 X_i)^T.
        omega_inv_X = torch.cholesky_solve(self.X, torch.linalg.cholesky(omega))
        weighted_gram_matrix = (self.X.mT @ omega_inv_X).sum(dim=0)
        weighted_cross_product = (
            omega_inv_X.mT @ self.mean_gaussian_params.unsqueeze(-1)
        ).sum(dim=0)
        beta = torch.linalg.solve(weighted_gram_matrix, weighted_cross_product).squeeze(
            -1
        )

        # Expand sum_i (psi_i - mu_i)(psi_i - mu_i)^T in terms of the sufficient statistics
        mu = (self.X @ beta.unsqueeze(-1)).squeeze(-1)
        mu_times_mean = mu.T @ self.mean_gaussian_params
        residual_second_moment = (
            self.second_moment_gaussian - mu_times_mean - mu_times_mean.T + mu.T @ mu
        )
        target_omega = clamp_eigen_values(residual_second_moment / self.nb_patients)

        return MStepProposal(beta=beta, omega=target_omega)
