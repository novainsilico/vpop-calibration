import torch
from typing import NamedTuple, Any


from vpop_calibration.saem.utils import stochastic_approximation, clamp_eigen_values
from vpop_calibration.config import device, default_dtype


class MStepProposal(NamedTuple):
    beta: torch.Tensor
    omega: torch.Tensor


class MStepState:
    def __init__(
        self,
        design_matrix: torch.Tensor,
        nb_chains: int,
        nb_patients: int,
        nb_pdu: int,
    ):
        # Gather the required properties from the statistical model
        self.X = design_matrix
        self.X_expanded = self.X.expand(nb_chains, -1, -1, -1)
        self.gram_matrix = (
            torch.matmul(self.X.transpose(-1, -2), self.X).sum(dim=0).to(device)
        )
        self.nb_chains = nb_chains
        self.nb_patients = nb_patients
        self.nb_pdu = nb_pdu

    @classmethod
    def from_init_gaussian_params(
        cls,
        design_matrix: torch.Tensor,
        nb_chains: int,
        nb_patients: int,
        nb_pdu: int,
        init_gaussian_params: torch.Tensor,
    ) -> "MStepState":
        instance = cls(
            design_matrix=design_matrix,
            nb_chains=nb_chains,
            nb_patients=nb_patients,
            nb_pdu=nb_pdu,
        )

        assert init_gaussian_params.shape == (
            instance.nb_chains,
            instance.nb_patients,
            instance.nb_pdu,
        )
        instance.cross_product = instance.compute_cross_product(init_gaussian_params)
        instance.outer_product, _ = instance.compute_outer_product(init_gaussian_params)
        return instance

    def get_state_dict(self) -> dict[str, Any]:
        return {
            "design_matrix": self.X.detach().cpu().numpy().tolist(),
            "nb_chains": self.nb_chains,
            "nb_patients": self.nb_patients,
            "nb_pdu": self.nb_pdu,
            "cross_product": self.cross_product.detach().cpu().numpy().tolist(),
            "outer_product": self.outer_product.detach().cpu().numpy().tolist(),
        }

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, Any]) -> "MStepState":
        instance = cls(
            design_matrix=torch.as_tensor(
                state_dict["design_matrix"], device=device, dtype=default_dtype
            ),
            nb_chains=state_dict["nb_chains"],
            nb_patients=state_dict["nb_patients"],
            nb_pdu=state_dict["nb_pdu"],
        )
        instance.cross_product = torch.as_tensor(
            state_dict["cross_product"], device=device, dtype=default_dtype
        )
        instance.outer_product = torch.as_tensor(
            state_dict["outer_product"], device=device, dtype=default_dtype
        )

        return instance

    def __eq__(self, other) -> bool:
        compared_attributes = [
            "cross_product",
            "outer_product",
            "X",
            "gram_matrix",
        ]

        for elem in compared_attributes:
            torch.testing.assert_close(getattr(self, elem), getattr(other, elem))
        return True

    def compute_cross_product(self, gaussian_params: torch.Tensor) -> torch.Tensor:
        prod = (
            (self.X_expanded.transpose(-1, -2) @ gaussian_params.unsqueeze(-1))
            .sum(dim=1)
            .mean(dim=0)
        )
        return prod

    def compute_outer_product(
        self, gaussian_params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the new outer product, given the gaussian parameters and the new linear estimator (beta).
        The outer product is computed on the CENTERED residuals resulting from the NEW beta estimation,
        see docs/saem_implementation.md

        TODO: this is not textbook SAEM, it's not clear what motivated this eager beta update. Investigate whether
        this yields better results in practice or whether it's an implementation error
        """

        # Ensure the cross_product was updated first
        new_beta = (
            torch.linalg.solve(self.gram_matrix, self.cross_product)
            .squeeze(-1)
            .to(device)
        )
        new_mu = (
            torch.matmul(self.X, new_beta.unsqueeze(0).unsqueeze(-1))
            .squeeze(-1)
            .to(device)
        )
        residuals = gaussian_params - new_mu.unsqueeze(0)
        residuals.unsqueeze_(-1)
        outer_prod_centered = (
            torch.matmul(residuals, residuals.transpose(-1, -2))
            .sum(dim=1)
            .mean(dim=0)
            .to(device)
        )
        return outer_prod_centered, new_beta

    def update(
        self, new_gaussian_params: torch.Tensor, learning_rate: float
    ) -> MStepProposal:
        """Given new values for the gaussian parameters, update the sufficient statistics and propose new estimates for beta and Omega, with stochastic approximation."""
        assert new_gaussian_params.shape == (
            self.nb_chains,
            self.nb_patients,
            self.nb_pdu,
        )

        target_cross_product = self.compute_cross_product(new_gaussian_params)
        self.cross_product = stochastic_approximation(
            previous=self.cross_product,
            new=target_cross_product,
            learning_rate=learning_rate,
        )
        target_outer_product, target_beta = self.compute_outer_product(
            new_gaussian_params
        )
        self.outer_product = stochastic_approximation(
            previous=self.outer_product,
            new=target_outer_product,
            learning_rate=learning_rate,
        )
        # Propose a new value for Omega based on the outerproduct, scaling by the number of patients
        target_omega = clamp_eigen_values(self.outer_product / self.nb_patients)

        return MStepProposal(beta=target_beta, omega=target_omega)


class CovarianceAwareMStepState(MStepState):
    """M-step where beta is the generalized least squares estimate weighted by Omega
    """

    @classmethod
    def from_init_gaussian_params(
        cls,
        design_matrix: torch.Tensor,
        nb_chains: int,
        nb_patients: int,
        nb_pdu: int,
        init_gaussian_params: torch.Tensor,
    ) -> "CovarianceAwareMStepState":
        instance = cls(
            design_matrix=design_matrix,
            nb_chains=nb_chains,
            nb_patients=nb_patients,
            nb_pdu=nb_pdu,
        )
        assert init_gaussian_params.shape == (nb_chains, nb_patients, nb_pdu)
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
            "nb_pdu": self.nb_pdu,
            "mean_gaussian_params": self.mean_gaussian_params.detach().cpu().numpy().tolist(),
            "second_moment_gaussian": self.second_moment_gaussian.detach().cpu().numpy().tolist(),
        }

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, Any]) -> "CovarianceAwareMStepState":
        instance = cls(
            design_matrix=torch.as_tensor(
                state_dict["design_matrix"], device=device, dtype=default_dtype
            ),
            nb_chains=state_dict["nb_chains"],
            nb_patients=state_dict["nb_patients"],
            nb_pdu=state_dict["nb_pdu"],
        )
        instance.mean_gaussian_params = torch.as_tensor(
            state_dict["mean_gaussian_params"], device=device, dtype=default_dtype
        )
        instance.second_moment_gaussian = torch.as_tensor(
            state_dict["second_moment_gaussian"], device=device, dtype=default_dtype
        )
        return instance

    def __eq__(self, other) -> bool:
        for elem in ["mean_gaussian_params", "second_moment_gaussian", "X"]:
            torch.testing.assert_close(getattr(self, elem), getattr(other, elem))
        return True

    def compute_mean_gaussian_params(self, gaussian_params: torch.Tensor) -> torch.Tensor:
        return gaussian_params.mean(dim=0)

    def compute_second_moment_gaussian(self, gaussian_params: torch.Tensor) -> torch.Tensor:
        return (
            (gaussian_params.unsqueeze(-1) @ gaussian_params.unsqueeze(-2))
            .sum(dim=1)
            .mean(dim=0)
        )

    def update(
        self, new_gaussian_params: torch.Tensor, learning_rate: float, omega: torch.Tensor
    ) -> MStepProposal:
        """
        beta = (sum_i X_i^T @ Omega^{-1} @ X_i)^-1 @ (sum_i X_i^T @ Omega^{-1} @ psi_i)
        """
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

        omega_inverse = torch.linalg.inv(omega)
        weighted_inversible_matrix = (self.X.mT @ omega_inverse @ self.X).sum(dim=0)
        weighted_cross_product = (
            self.X.mT @ omega_inverse @ self.mean_gaussian_params.unsqueeze(-1)
        ).sum(dim=0)
        beta = torch.linalg.solve(weighted_inversible_matrix, weighted_cross_product).squeeze(-1)

        mu = (self.X @ beta.unsqueeze(-1)).squeeze(-1)
        mu_times_mean = mu.T @ self.mean_gaussian_params
        residual_outer_product = (
            self.second_moment_gaussian - mu_times_mean - mu_times_mean.T + mu.T @ mu
        )
        target_omega = clamp_eigen_values(residual_outer_product / self.nb_patients)

        return MStepProposal(beta=beta, omega=target_omega)
