import warnings
import torch
from typing import NamedTuple, Any
import numpy as np
import pandas as pd

from vpop_calibration.structural_model.base import StructuralModel
from vpop_calibration.pynlme.data import ObsData
from vpop_calibration.pynlme.indexing import DataIndex
from vpop_calibration.pynlme.params import MixedEffectParameters
from vpop_calibration.pynlme.utils import init_transform_function
from vpop_calibration.pynlme.residuals import (
    log_likelihood_observation,
    ResidualErrorEstimates,
)
from vpop_calibration.pynlme.config import NlmeConfigDict
from vpop_calibration.config import device, smoke_test, default_dtype
from vpop_calibration.utils import add_unique_id


class LogPosteriorPrediction(NamedTuple):
    log_posterior: torch.Tensor
    gaussian_params: torch.Tensor
    predictions: torch.Tensor


class NlmeModelState(NamedTuple):
    beta: torch.Tensor
    omega: torch.Tensor
    log_mi: torch.Tensor
    res_var: ResidualErrorEstimates
    surv_coeffs: torch.Tensor

    def get_state_dict(self) -> dict[str, Any]:
        state_dict = {
            key: val.detach().cpu().numpy().tolist()
            for key, val in self._asdict().items()
            if key != "res_var"
        }
        state_dict["res_var"] = self.res_var.get_state_dict()
        return state_dict

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, Any]) -> "NlmeModelState":
        instance = cls(
            res_var=ResidualErrorEstimates.from_state_dict(state_dict["res_var"]),
            **{
                k: torch.as_tensor(v, device=device, dtype=default_dtype)
                for k, v in state_dict.items()
                if k != "res_var"
            },
        )
        return instance

    def __eq__(self, other) -> bool:
        compared_attributes = ["beta", "omega", "log_mi", "res_var", "surv_coeffs"]

        for elem in compared_attributes:
            torch.testing.assert_close(getattr(self, elem), getattr(other, elem))
        return True


class StatisticalModel:
    def __init__(
        self,
        structural_model: StructuralModel,
        dataset: ObsData,
        input_params: MixedEffectParameters,
        config: NlmeConfigDict = NlmeConfigDict(),
    ):
        """Non-linear mixed effects model

        Create a NLME model from three main elements: structural model, observed data and initial values of the population parameters. This class is the main user entrypoint for simulating distributed data and computing likelihood.

        Args:
            structural_model (StructuralModel): The deterministic model equations
            dataset (ObsData): The observed longitudinal data.
            input_params (MixedEffectParameters): The user-defined initial parameter values and configuration.
            config (NlmeConfigDict): configuration options
        """
        # -- Class composition
        self.structural_model = structural_model
        self.data = dataset
        self.input_params = input_params
        self.config = config
        if smoke_test:
            # Override with test config
            self.config = self.config._replace(
                progress_bar=False, live_plot=False, max_samples=10
            )

        # -- Attributes initialization
        self.mi_names = self.input_params.mi_names
        self.nb_mi = len(self.mi_names)
        self.random_effect_names = self.input_params.random_effect_names
        self.nb_random_effects = len(self.random_effect_names)
        self.covariate_names = self.input_params.covariates
        self.nb_covariates = len(self.covariate_names)
        self.beta_names = self.input_params.beta_names
        self.nb_betas = len(self.beta_names)
        self.effect_covariate_names = self.input_params.effect_covariate_names
        self.nb_effect_covariates = len(self.effect_covariate_names)
        self.covariate_coeff_names = self.input_params.covariate_coeff_names
        self.surv_coeff_names = self.input_params.surv_coeff_names
        self.nb_surv_coeffs = len(self.surv_coeff_names)
        self.descriptors = (
            self.covariate_names + self.random_effect_names + self.mi_names + self.surv_coeff_names
        )
        self.nb_descriptors = len(self.descriptors)
        self.patients = self.data.patients
        self.nb_patients = len(self.patients)
        self.nb_chains = self.config.nb_chains

        # -- Validation
        # Validate observed data against the user-specified parameters
        self.input_params.validate_data(self.data)
        # Validate the structural model against user-specified parameters
        assert set(self.descriptors) == set(
            self.structural_model.parameter_names
        ), f"Inconsistent parameter set between patient data and structural model:\nIn the data: {set(self.descriptors)}\nIn the structural model: {set(self.structural_model.parameter_names)}"

        # -- Mapping
        # Map structural model inputs with NLME parameters
        self.nlme_descriptor_to_struct_model_input = torch.as_tensor(
            [
                self.descriptors.index(param)
                for param in self.structural_model.parameter_names
            ],
            device=device,
        ).long()
        # Map outputs the other way (struct model -> nlme model)
        self.struct_model_outputs_to_nlme_output = torch.as_tensor(
            [
                self.data.all_output_names.index(out)
                for out in self.input_params.all_output_names
            ]
        )

        # Map observation indices to structural model reference values
        # This applies to output names, protocol arms and tasks
        # The ordering coming from the structural model takes precedence.
        self.output_names = self.structural_model.output_names
        self.protocol_arms = self.structural_model.protocol_arms
        self.nb_protocols = len(self.protocol_arms)
        self.task_names = self.structural_model.task_names
        self.nb_tasks = len(self.task_names)

        self.data.remap_all_indexings(
            new_output_names=self.structural_model.output_names,
            new_protocol_arms=self.protocol_arms,
            new_tasks=self.task_names,
        )

        # -- NLME state initialization
        # Initiate the nlme model parameters in torch tensors
        init_beta = torch.as_tensor(
            self.input_params.beta_init, device=device, dtype=default_dtype
        )
        init_omega = torch.diag(
            torch.as_tensor(
                self.input_params.omega_init,
                device=device,
                dtype=default_dtype,
            )
        )
        init_mi = torch.as_tensor(
            self.input_params.mu_mi_init,
            device=device,
            dtype=default_dtype,
        )
        init_sigma = ResidualErrorEstimates.from_initial_values(
            error_models=self.input_params.error_model,
            output_names=self.output_names,
        )

        init_surv_coeffs = torch.as_tensor(
            self.input_params.surv_coeff_init, device=device, dtype=default_dtype
        )

        init_params = NlmeModelState(
            beta=init_beta,
            omega=init_omega,
            log_mi=init_mi,
            res_var=init_sigma,
            surv_coeffs=init_surv_coeffs,
        )

        self.set_current_parameters(pop_params=init_params)

        # Create design matrices
        self.init_all_design_matrices()

        # Assemble patients covariates tensors
        self.data.init_covariate_values(self.covariate_names)

        # Initiate transforms
        self.random_effect_transform = init_transform_function(
            self.input_params.random_effect_parameters, self.random_effect_names
        )

        self.mi_transform = init_transform_function(
            self.input_params.model_intrinsic, self.mi_names
        )

    def get_state_dict(self) -> dict[str, Any]:
        state_dict = {
            "input_params": self.input_params.get_state_dict(),
            "config": self.config.get_state_dict(),
            "current_params": self.current_params.get_state_dict(),
        }
        return state_dict

    @classmethod
    def from_state_dict(
        cls,
        state_dict: dict[str, Any],
        dataset: ObsData,
        structural_model: StructuralModel,
    ) -> "StatisticalModel":
        instance = cls(
            structural_model=structural_model,
            dataset=dataset,
            input_params=MixedEffectParameters.from_state_dict(
                state_dict=state_dict["input_params"]
            ),
            config=NlmeConfigDict.from_state_dict(state_dict=state_dict["config"]),
        )
        pop_params = NlmeModelState.from_state_dict(
            state_dict=state_dict["current_params"]
        )
        instance.set_current_parameters(pop_params=pop_params)
        return instance

    def init_design_matrix(self, patient_covariates: dict) -> torch.Tensor:
        """
        Creates the design matrix X_i for a single individual based on the model's covariate map.
        This matrix will be multiplied with population betas so that log(theta_i[random effect parameters]) = X_i @ betas + eta_i.
        """
        design_matrix_X_i = torch.zeros((self.nb_random_effects, self.nb_betas), device=device)
        col_idx = 0
        for i, param in enumerate(self.random_effect_names):
            design_matrix_X_i[i, col_idx] = 1.0
            col_idx += 1
            param_covariates = self.input_params.random_effect_parameters[param].covariate_effects
            if param_covariates is not None:
                for covariate in param_covariates:
                    design_matrix_X_i[i, col_idx] = float(patient_covariates[covariate])
                    col_idx += 1
        return design_matrix_X_i

    def init_all_design_matrices(
        self,
    ) -> None:
        """Creates a design matrix for each unique individual based on their covariates."""
        # Initiate the individual patients' design matrices
        self.design_matrices = {}
        if self.nb_effect_covariates == 0:
            # No covariates: all design matrices are the identity matrix
            assert (
                self.nb_betas == self.nb_random_effects
            ), "No covariates are identified, yet the number of random-effect parameters and the number of betas differ."
            ind_design_matrix = torch.diag(torch.ones((self.nb_random_effects), device=device))
            for ind_id in self.patients:
                self.design_matrices[ind_id] = ind_design_matrix
        else:
            # The NLME model contains covariates
            for ind_id in self.patients:
                individual_covariates = (
                    self.data.patients_df.loc[
                        self.data.patients_df["id"] == ind_id, self.effect_covariate_names
                    ]
                    .drop_duplicates()
                    .iloc[0]
                )
                covariates_dict = individual_covariates.to_dict()
                self.design_matrices[ind_id] = self.init_design_matrix(covariates_dict)
            self.warn_about_uncentred_covariates()
        # Assemble the full design matrix
        self.full_design_matrix = torch.stack(
            [self.design_matrices[p] for p in self.patients]
        ).to(device)

    def warn_about_uncentred_covariates(self) -> None:
        patients = self.data.patients_df.drop_duplicates(subset="id")
        for param in self.random_effect_names:
            covariate_effects = self.input_params.random_effect_parameters[
                param
            ].covariate_effects
            for covariate, effect in (covariate_effects or {}).items():
                values = patients[covariate].astype(float)
                if values.nunique() == 2:  # e.g. "gender"
                    continue
                mean, standard_deviation = values.mean(), values.std(ddof=0)
                if abs(mean) > 2 * standard_deviation:
                    warnings.warn(
                        f"The covariate {covariate} is not centred (mean {mean:.2f}, standard deviation {standard_deviation:.2f}): the typical value of {param} and its coefficient {effect.coef_name} will be hard to separate. Subtract a reference value, for example its mean."
                    )

    def update_omega(self, omega: torch.Tensor) -> None:
        """Update the covariance matrix of the NLME model and the distribution of random effects."""

        if hasattr(self, "omega_pop"):
            expected_shape = self.omega_pop.shape
        else:
            expected_shape = (self.nb_random_effects, self.nb_random_effects)
        assert (
            omega.shape == expected_shape
        ), f"Wrong shape in omega update: {omega.shape}, expected: {expected_shape}"

        self.omega_pop = omega
        self.omega_pop_lower_chol = torch.linalg.cholesky(self.omega_pop).to(device)
        self.eta_distribution = torch.distributions.MultivariateNormal(
            loc=torch.zeros(self.nb_random_effects, device=device),
            covariance_matrix=self.omega_pop,
        )

    def update_res_var(self, residual_var: ResidualErrorEstimates) -> None:
        """Update the residual variance of the NLME model, while ensuring it remains positive."""

        assert residual_var.nb_outputs == self.input_params.nb_outputs, (
            f"Wrong number of outputs in residual variance update: "
            f"{residual_var.nb_outputs}, expected: {self.input_params.nb_outputs}"
        )
        residual_var.assert_initialized()
        self.residual_var: ResidualErrorEstimates = residual_var.sanitized()

    def update_betas(self, betas: torch.Tensor) -> None:
        """Update the betas of the NLME model."""

        if hasattr(self, "population_betas"):
            expected_shape = self.population_betas.shape
        else:
            expected_shape = (self.nb_betas,)
        assert (
            betas.shape == expected_shape
        ), f"Wrong shape in Betas update: {betas.shape}, expected: {expected_shape}"

        self.population_betas = betas

    def update_log_mi(self, log_mi: torch.Tensor) -> None:
        """Update the model intrinsic parameter values of the NLME model."""

        if hasattr(self, "log_mi"):
            expected_shape = self.log_mi.shape
        else:
            expected_shape = (self.nb_mi,)
        assert (
            log_mi.shape == expected_shape
        ), f"Wrong shape in model intrinsic parameters update: {log_mi.shape}, expected: {expected_shape}"

        self.log_mi = log_mi

    def update_surv_coeffs(self, surv_coeffs: torch.Tensor) -> None:
        if hasattr(self, "surv_coeffs"):
            expected_shape = self.surv_coeffs.shape
        else:
            expected_shape = (self.nb_surv_coeffs,)
        assert surv_coeffs.shape == expected_shape

        self.surv_coeffs = surv_coeffs

    def set_current_parameters(self, pop_params: NlmeModelState):
        """Update or initialize the current population parameter values

        Args:
            omega (torch.Tensor): The random effects covariance matrix
            beta (torch.Tensor): The fixed effects vector (means and covariates)
            log_mi (torch.Tensor): The model intrinsic parameters (log-transformed)
            res_var (torch.Tensor): The residual error variance per output
        """
        self.current_params = pop_params
        self.update_omega(pop_params.omega)
        self.update_betas(pop_params.beta)
        self.update_log_mi(pop_params.log_mi)
        self.update_res_var(pop_params.res_var)
        self.update_surv_coeffs(pop_params.surv_coeffs)

    # @torch.compile
    def sample_etas(self, nb_samples: int) -> torch.Tensor:
        """Sample individual random effects on all from the current estimate of Omega

        Returns:
            torch.Tensor (nb_samples, nb_patients, nb_random_effects) : individual random effects for all patients in the population, one per chain, per patient, and per random-effect parameter.
        """
        etas = self.eta_distribution.expand([self.nb_patients]).sample([nb_samples])
        return etas

    def log_prior_etas(self, etas: torch.Tensor) -> torch.Tensor:
        """Compute log-prior of random effect samples (etas)

        Args:
            etas (torch.Tensor): Individual samples, assuming eta_i ~ N(0, Omega)

        Returns:
            torch.Tensor [nb_eta_i x nb_random_effects]: Values of log-prior, computed according to:

            P(eta) = (1/sqrt((2pi)^k * |Omega|)) * exp(-0.5 * eta.T * omega.inv * eta)
            log P(eta) = -0.5 * (k * log(2pi) + log|Omega| + eta.T * omega.inv * eta)

        """
        nb_patients = etas.shape[1]
        assert etas.shape[2] == self.nb_random_effects

        log_priors: torch.Tensor = (
            self.eta_distribution.expand([nb_patients]).log_prob(etas).to(device)
        )
        return log_priors

    # --- Parameter transformation methods
    # @torch.compile
    def _etas_to_gaussian(
        self, etas: torch.Tensor, design_matrix: torch.Tensor
    ) -> torch.Tensor:
        """Atomic method to combine random effects and a design matrix into gaussian parameters."""
        nb_samples = etas.shape[0]

        expanded_design_matrix = design_matrix.expand(nb_samples, -1, -1, -1)
        gaussian_params = expanded_design_matrix @ self.population_betas + etas
        return gaussian_params

    # @torch.compile
    def convert_etas_to_gaussian_all_patients(self, etas: torch.Tensor) -> torch.Tensor:
        """Compute individual (gaussian) parameters from random effects chains

        Args:
            individual_etas (torch.Tensor): Individual random effects samples. Size: (nb_chains, nb_patients, nb_random_effects)

        Returns:
            torch.Tensor: The individual parameters in gaussian (unconstrained) space. Size: (nb_chains, nb_patients, nb_random_effects)
        """
        nb_samples = etas.shape[0]
        assert etas.shape == torch.Size(
            [nb_samples, self.nb_patients, self.nb_random_effects]
        ), f"Wrong shape of etas passed to `transform_etas_to_gaussian`: {etas.shape}"

        gaussian_params = self._etas_to_gaussian(
            etas=etas, design_matrix=self.full_design_matrix
        )

        return gaussian_params

    # @torch.compile
    def convert_gaussian_to_physical(
        self, psi: torch.Tensor, log_mi: torch.Tensor, surv_coeffs: torch.Tensor
    ) -> torch.Tensor:
        """Transform gaussian parameters to physical parameters (thetas)

        Args:
            psi (torch.Tensor): Tensor of individual unconstrained parameter values, converted from etas with `convert_etas_to_gaussian`. Size: (nb_chains, nb_patients, nb_random_effects)
            log_mi (torch.Tensor): Tensor of current estimates for the (transformed) model intrinsic parameters.
            surv_coeffs (torch.Tensor): Tensor of estimates for the survival model coefficients

        Returns:
            torch.Tensor: Tensor of individual physical parameter values. Both random-effect parameters and MIs are included. Size: (nb_chains, nb_patients, nb_random_effects + nb_mi)
        """
        nb_patients_local = psi.shape[1]
        assert psi.shape[2] == self.nb_random_effects
        assert (
            log_mi.dim() == surv_coeffs.dim()
        ), "Incompatible model intrinsics and survival coefficients"

        if log_mi.dim() == 1:
            # Regular case: fixed effects are fixed
            psi_expanded = psi
            nb_samples_physical = psi.shape[0]
            log_mi_expanded = log_mi.expand(nb_samples_physical, nb_patients_local, -1)
            surv_coeffs_expanded = surv_coeffs.expand(
                nb_samples_physical, nb_patients_local, self.nb_surv_coeffs
            )
        elif log_mi.dim() == 2:
            # Fixed effects optimization: when computing the gradient, we compute batched of fixed effect values, but the gaussian parameters have to be fixed
            assert (
                psi.shape[0] == 1
            ), "Unexpected gaussian parameter shape in multiple fixed effects evaluation"
            nb_samples_mi = log_mi.shape[0]
            assert surv_coeffs.shape[0] == nb_samples_mi
            psi_expanded = psi.expand(nb_samples_mi, -1, -1)
            log_mi_expanded = log_mi.unsqueeze(1).expand(-1, nb_patients_local, -1)
            surv_coeffs_expanded = surv_coeffs.unsqueeze(1).expand(
                -1, nb_patients_local, self.nb_surv_coeffs
            )
        else:
            raise ValueError(f"Unexpected fixed effect tensor dimension {log_mi.dim()}")

        # Apply the transforms
        random_effects = self.random_effect_transform(psi_expanded)
        mi = self.mi_transform(log_mi_expanded)

        phi = torch.cat((random_effects, mi, surv_coeffs_expanded), dim=-1).to(device)
        return phi

    # @torch.compile
    def _combine_physical_covariates(
        self,
        physical_params: torch.Tensor,
        covariates: torch.Tensor,
    ) -> torch.Tensor:
        """Atomic method to combine physical parameters, survival model coefficients and covariates"""
        nb_samples = physical_params.shape[0]
        nb_patients_local = physical_params.shape[1]
        assert physical_params.shape[2] == self.nb_random_effects + self.num_fixed_effects()
        assert covariates.shape == (
            nb_patients_local,
            self.nb_covariates,
        ), f"Inconsistent shapes provided in _combine_physical_covariates:\n{physical_params.shape=}\n{covariates.shape=}"

        covariates_expanded = covariates.expand(nb_samples, -1, -1)
        theta = torch.cat((covariates_expanded, physical_params), dim=-1)

        return theta

    # @torch.compile
    def convert_physical_to_thetas_all_patients(
        self, physical_params: torch.Tensor
    ) -> torch.Tensor:
        """Assemble patient individual parameters

        The patient individual parameters are assembled, always in the following order (covariates, random-effect parameters, mi).

        Args:
            physical_params (Tensor): Parameters converted to the physical space with `convert_gaussian_to_physical`

        Returns:
            torch.Tensor: One parameter set for each patient. Size (nb_samples, nb_patients, nb_descriptors)
        """
        nb_samples = physical_params.shape[0]
        assert physical_params.shape == (
            nb_samples,
            self.nb_patients,
            self.nb_random_effects + self.num_fixed_effects(),
        )
        theta = self._combine_physical_covariates(
            physical_params=physical_params, covariates=self.data.patients_covariates_full
        )
        assert theta.shape == (nb_samples, self.nb_patients, self.nb_descriptors)
        return theta

    def _combine_thetas_and_time(
        self, theta: torch.Tensor, time: torch.Tensor
    ) -> torch.Tensor:
        nb_samples = theta.shape[0]
        nb_patients_local = theta.shape[1]

        assert theta.shape[2] == self.nb_descriptors

        assert time.dim() == 1
        nb_time_steps = time.shape[0]

        theta_expanded = (
            theta[:, :, self.nlme_descriptor_to_struct_model_input]
            .unsqueeze(-2)
            .expand((-1, -1, nb_time_steps, -1))
        )
        time_steps_expanded = (
            time.unsqueeze(0).unsqueeze(-1).repeat((nb_patients_local, 1, 1))
        )
        struct_model_inputs = torch.cat(
            (theta_expanded, time_steps_expanded.expand(nb_samples, -1, -1, -1)), dim=-1
        )
        assert struct_model_inputs.shape == (
            nb_samples,
            nb_patients_local,
            nb_time_steps,
            self.nb_descriptors + 1,
        ), f"Unexpected shape {struct_model_inputs.shape}"

        return struct_model_inputs

    def convert_etas_to_thetas(self, etas: torch.Tensor) -> torch.Tensor:
        """Converts etas (population model samples) to thetas (physical parameters
        values)
        """
        gaussian = self.convert_etas_to_gaussian_all_patients(etas)
        physical = self.convert_gaussian_to_physical(
            psi=gaussian,
            log_mi=self.log_mi,
            surv_coeffs=self.surv_coeffs,
        )
        return self.convert_physical_to_thetas_all_patients(physical_params=physical)

    def convert_thetas_to_model_parameters_all_patients(
        self, theta: torch.Tensor
    ) -> torch.Tensor:
        """Assemble model inputs

        Args:
            thetas (torch.Tensor): Parameter values per patient

        Returns:
            torch.Tensor: the full inputs required to simulate all patients on all time steps. Size (nb_samples, nb_patients, nb_time_steps, nb_descriptors+1).
        """
        struct_model_inputs = self._combine_thetas_and_time(
            theta=theta, time=self.data.global_timesteps
        )
        return struct_model_inputs

    def _predict(
        self, inputs: torch.Tensor, pred_index: DataIndex
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_mean, pred_var = self.structural_model.simulate(
            X=inputs, prediction_index=pred_index
        )
        return pred_mean, pred_var

    def predict_all_patients(self, inputs: torch.Tensor):
        """Return model predictions for all patients

        This function carries the number of chains in the batch dimension (0).

        Args:
            thetas (torch.Tensor): Parameter values per patient. Size (nb_samples, nb_patients, nb_time_steps, nb_descriptors + 1)

        Returns:
            torch.Tensor: predicted mean. Size (nb_samples, nb_patients, nb_time_steps, nb_outputs)
            torch.Tensor: predicted variance (if applicable). Size (nb_samples, nb_patients, nb_time_steps, nb_outputs)
        """
        nb_samples = inputs.shape[0]
        assert inputs.shape == (
            nb_samples,
            self.nb_patients,
            self.data.nb_global_timesteps,
            self.nb_descriptors + 1,
        )
        pred_mean, pred_var = self._predict(
            inputs=inputs, pred_index=self.data.full_obs.obs_index
        )

        assert pred_mean.shape == (
            nb_samples,
            self.data.nb_total_observations,
        ), f"Expected ({nb_samples}, {self.data.nb_total_observations}), \nActual: {pred_mean.shape}"

        return pred_mean, pred_var

    def log_posterior_etas_all_patients(
        self, etas: torch.Tensor
    ) -> LogPosteriorPrediction:
        nb_samples = etas.shape[0]
        assert etas.shape == (nb_samples, self.nb_patients, self.nb_random_effects)

        gaussian_params = self.convert_etas_to_gaussian_all_patients(etas)
        physical_params = self.convert_gaussian_to_physical(
            psi=gaussian_params, log_mi=self.log_mi, surv_coeffs=self.surv_coeffs
        )
        thetas = self.convert_physical_to_thetas_all_patients(physical_params)
        inputs = self.convert_thetas_to_model_parameters_all_patients(thetas)
        pred, _ = self.predict_all_patients(inputs)

        log_prior = self.log_prior_etas(etas)
        assert log_prior.shape == (nb_samples, self.nb_patients)

        log_likelihood_obs = log_likelihood_observation(
            self.data.full_obs,
            pred,
            self.residual_var,
            self.config.residual_min_variance,
        )
        assert log_likelihood_obs.shape == (nb_samples, self.nb_patients)

        log_posterior = log_likelihood_obs + log_prior

        return LogPosteriorPrediction(
            log_posterior=log_posterior,
            gaussian_params=gaussian_params,
            predictions=pred,
        )

    def convert_theta_to_dataframe(self, theta: torch.Tensor) -> pd.DataFrame:
        """Convert patient physical parameters to a dataframe, one row per patient.

        Args:
            theta (torch.Tensor): Patient parameters @ (N, P, nb_descriptors). For
                N > 1, the P patient rows are repeated for each of the N batch elements,
                in order.
        """
        nb_batches = theta.shape[0]  # N
        reshaped_theta = theta.flatten(0, 1)  # (N*P, nb_descriptors)
        vpop = pd.DataFrame(
            reshaped_theta.detach().cpu().numpy(),
            columns=self.descriptors,
        )
        vpop["id"] = np.tile(self.patients, nb_batches)

        return vpop

    def num_fixed_effects(self) -> int:
        """Return the number of fixed effects: model intrinsic ("MI")
        and survival coefficients
        """
        return self.nb_mi + self.nb_surv_coeffs

    def has_fixed_effects(self) -> bool:
        """Whether there are fixed effects in the statistical model"""
        return self.num_fixed_effects() > 0

    def to_jinko_vpop(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """
        Takes a dataframe containing samples and converts it to a
        jinko-compatible vpop format:

           1. Only keeps the columns corresponding to model parameters
           2. renames the "id" column to "patientIndex" which is the expected
           column name for a jinko vpop

        Args:
            - `input_df`: a pandas DataFrame

        Returns:
            pd.DataFrame: a pandas DataFrame in a jinko-compatible vpop format
        """
        id_and_descriptors = input_df[["id"] + [*self.descriptors]]
        jinko_vpop = id_and_descriptors.rename(columns={"id": "patientIndex"})
        return jinko_vpop

    def population_model_samples(self, nb_samples: int) -> pd.DataFrame:
        etas = self.sample_etas(nb_samples)
        thetas = self.convert_etas_to_thetas(etas=etas)
        return add_unique_id(self.convert_theta_to_dataframe(thetas))
