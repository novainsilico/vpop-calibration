import warnings
import torch
from typing import Literal, Any
import numpy as np
import pandas as pd
import pandera.pandas as pa
from vpop_calibration.compatibility import tqdm
from vpop_calibration.metropolis_hastings import MetropolisHastingsState
from vpop_calibration.pynlme.model import NlmeModelState, StatisticalModel
from vpop_calibration.pynlme.residuals import (
    add_predictive_error,
    calculate_residuals,
    compute_error_variance,
    log_likelihood_observation,
)
from vpop_calibration.config import smoke_test, device, default_dtype
from vpop_calibration.pynlme.conditional_distribution import (
    ConditionalDistributionSampler,
)
from vpop_calibration.pynlme.importance_sampling import ImportanceSampler

ResidualType = Literal["pwres", "iwres", "npde"]


class WeightedResidualsSchema(pa.DataFrameModel):
    id: str
    time: float
    output_name: str
    residual_value: float = pa.Field(coerce=True)
    residual_type: str


def state_value(state: NlmeModelState, field: str, position: tuple) -> float:
    owner = state.res_var if field.endswith("variance") else state
    return getattr(owner, field)[position].item()


def state_parameters(model: StatisticalModel) -> dict[str, tuple[str, tuple, float]]:
    """Scalar parameters of the current model state, on the scale SAEM works on
    (beta, lower triangle of Omega, transformed MI, survival coefficients, residual
    variances): name -> (field of NlmeModelState, position in the field, scale)."""
    state = model.current_params
    residual_var = state.res_var
    entries = []
    for k, name in enumerate(model.beta_names):
        if name in model.random_effect_names:
            transform = model.input_params.random_effect_parameters[
                name
            ].constraint.transform
            entries.append((f"{transform}_{name}", "beta", (k,), True))
        else:
            entries.append((name, "beta", (k,), False))
    for row in range(model.nb_random_effects):
        for col in range(row + 1):
            name = f"omega_{model.random_effect_names[row]}"
            if col != row:
                name += f"_{model.random_effect_names[col]}"
            entries.append((name, "omega", (row, col), False))
    for k, name in enumerate(model.mi_names):
        transform = model.input_params.model_intrinsic[name].constraint.transform
        entries.append((f"{transform}_{name}", "log_mi", (k,), True))
    for k, name in enumerate(model.surv_coeff_names):
        entries.append((name, "surv_coeffs", (k,), False))
    for k, output in enumerate(model.output_names):
        for field, active in [
            ("additive_variance", residual_var.additive_output[k]),
            ("proportional_variance", residual_var.proportional_output[k]),
        ]:
            if active:
                entries.append((f"{field}_{output}", field, (k,), False))

    parameters = {}
    for name, field, position, transformed in entries:
        if transformed:
            scale = 1.0
        elif field == "omega":
            row, col = position
            scale = torch.sqrt(state.omega[row, row] * state.omega[col, col]).item()
        else:
            # 0.1 in case the variable is estimated to 0, manually tuned on score_diagnostics notebook
            scale = max(abs(state_value(state, field, position)), 0.1)
        parameters[name] = (field, position, scale)
    return parameters


def shifted_state(
    state: NlmeModelState, field: str, position: tuple, shift: float
) -> NlmeModelState | None:
    """Copy of the state with one parameter shifted. Returns None if Omega is no longer positive definite or a residual
    variance no longer positive."""
    owner = state.res_var if field.endswith("variance") else state
    values = getattr(owner, field).clone()
    values[position] += shift
    if field == "omega":
        values[position[::-1]] = values[position]  # Omega_kl and Omega_lk move together
        if torch.linalg.eigvalsh(values).min() <= 0:
            return None
    if field.endswith("variance"):
        if values[position] <= 0:
            return None
        return state._replace(res_var=owner._replace(**{field: values}))
    return state._replace(**{field: values})


# Here starts the juicy part of the code
def complete_log_likelihood(model, state, gaussian_params, predictions):
    """log p(y_i, phi_i; state) per (sample, patient), with phi_i fixed."""
    if not (
        torch.equal(state.log_mi, model.log_mi)
        and torch.equal(state.surv_coeffs, model.surv_coeffs)
    ):
        physical_params = model.convert_gaussian_to_physical(
            psi=gaussian_params, log_mi=state.log_mi, surv_coeffs=state.surv_coeffs
        )
        thetas = model.convert_physical_to_thetas_all_patients(physical_params)
        model_inputs = model.convert_thetas_to_model_parameters_all_patients(thetas)
        predictions, _ = model.predict_all_patients(model_inputs)
    etas = gaussian_params - model.full_design_matrix @ state.beta
    log_prior_etas_term = torch.distributions.MultivariateNormal(
        loc=torch.zeros(model.nb_random_effects, device=device, dtype=default_dtype),
        covariance_matrix=state.omega,
    ).log_prob(etas)
    log_likelihood_observation_term = log_likelihood_observation(
        model.data.full_obs,
        predictions,
        state.res_var,
        model.config.residual_min_variance,
    )
    return log_prior_etas_term + log_likelihood_observation_term


class ModelDiagnostics:
    def __init__(
        self,
        nlme_model: StatisticalModel,
    ):
        self.model = nlme_model
        self.population_mean_predictions_df: pd.DataFrame | None = None
        self.population_residuals: (
            pa.typing.DataFrame[WeightedResidualsSchema] | None
        ) = None
        self.iwres: pa.typing.DataFrame[WeightedResidualsSchema] | None = None
        self.sampler = ConditionalDistributionSampler(nlme_model=self.model)
        self.importance_sampler = ImportanceSampler(
            model=self.model,
            df=self.model.config.importance_sampling_df,
        )
        self.shrinkage: torch.Tensor | None = None
        self.vpc: pd.DataFrame | None = None
        self.cached_population_predictions: torch.Tensor | None = None
        self.log_likelihood_around_estimates: pd.DataFrame | None = None
        self.normalized_scores: pd.DataFrame | None = None
        self.fisher_information_matrix: pd.DataFrame | None = None
        self.standard_errors: pd.DataFrame | None = None
        self.estimation_verdict: tuple[str, str] | None = None

    def get_state_dict(self) -> dict[str, Any]:
        state_dict = {
            "sampler": self.sampler.get_state_dict(),
            "importance_sampler": self.importance_sampler.get_state_dict(),
        }

        return state_dict

    @classmethod
    def from_state_dict(
        cls, state_dict: dict[str, Any], nlme_model: StatisticalModel
    ) -> "ModelDiagnostics":
        instance = cls(nlme_model=nlme_model)
        instance.sampler = ConditionalDistributionSampler.from_state_dict(
            state_dict=state_dict["sampler"], model=nlme_model
        )
        instance.importance_sampler = ImportanceSampler.from_state_dict(
            model=nlme_model, state_dict=state_dict["importance_sampler"]
        )
        return instance

    def sample_conditional_distribution(
        self,
        nb_samples: int = 100,
        optimizer_last_state: MetropolisHastingsState | None = None,
    ) -> None:
        self.sampler.run_sampler(
            nb_samples=nb_samples, optimizer_last_state=optimizer_last_state
        )
        self.log_likelihood_around_estimates = None
        self.normalized_scores = None
        self.fisher_information_matrix = None
        self.standard_errors = None
        self.estimation_verdict = None

    def compute_iwres(self) -> None:
        """Compute Individual Weighted Residuals (IWRES), following the formula :

        IWRES_(ij) = ( y_ij - f(t_ij, psi_i) ) / g(t_ij, psi_i)
        where psi_i are the patients empirical bayesian estimators.

        Returns:
            dict: IWRES with patientId as key, with IWRES and timesteps for each patient
        """
        if not hasattr(self.sampler, "map"):
            print("No MAPs available, computing them...")
            self.sample_conditional_distribution()
        assert hasattr(self.sampler, "map")

        map_physical_params = self.sampler.map.physical_params_samples
        assert map_physical_params.shape == (
            1,
            self.model.nb_patients,
            self.model.nb_random_effects + self.model.nb_mi,
        ), f"{map_physical_params.shape}"

        # Assemble the thetas by adding the covariates
        theta = self.model.convert_physical_to_thetas_all_patients(
            physical_params=map_physical_params
        )
        model_inputs = self.model.convert_thetas_to_model_parameters_all_patients(
            theta=theta
        )
        simulated_tensor, _ = self.model.predict_all_patients(inputs=model_inputs)

        # Compute residuals and variance
        residuals = calculate_residuals(
            observed_data=self.model.data.full_obs,
            predictions=simulated_tensor,
        )

        variance = compute_error_variance(
            observations=self.model.data.full_obs,
            predictions=simulated_tensor,
            residual_error=self.model.residual_var,
            min_variance=self.model.config.residual_min_variance,
        )

        iwres_full = residuals / torch.sqrt(variance)
        iwres_full.squeeze_(0)

        iwres_list = []

        # Separate IWRES per patient in a dict
        for i, patient_id in enumerate(
            self.model.data.full_obs.obs_index.id.ref_values
        ):
            this_patient_rows = self.model.data.full_obs.obs_index.id.index_values == i
            this_patient_iwres = (
                iwres_full[this_patient_rows].squeeze().detach().cpu().numpy()
            )
            this_patient_time = self.model.data.individual_observations[
                patient_id
            ].obs_index.time.raw_values
            this_patient_output_name = self.model.data.individual_observations[
                patient_id
            ].obs_index.output_name.raw_values
            this_patient_residuals = pd.DataFrame(
                {
                    "id": patient_id,
                    "time": this_patient_time,
                    "residual_value": this_patient_iwres,
                    "residual_type": "iwres",
                    "output_name": this_patient_output_name,
                }
            )
            iwres_list.append(this_patient_residuals)
        self.iwres = WeightedResidualsSchema.validate(pd.concat(iwres_list))

    def simulate_population_samples(
        self, nb_samples=100, chunk_size=20
    ) -> torch.Tensor:
        """
        Sample from the POPULATION distribution (NOT the conditional one), simulates the model and return
        the predictions tensor.
        The eta samples are split by chunks of size 'chunk_size', mostly such that we can display a progress bar
        """
        if smoke_test:
            nb_samples = 3
        # Sample etas in order to approximate mean E(y_i) and variance V_i
        etas = self.model.sample_etas(nb_samples)
        chunks = torch.split(etas, chunk_size, dim=0)
        predictions = []
        with tqdm(
            total=nb_samples,
            desc="Simulating population",
            disable=not self.model.config.progress_bar,
        ) as pbar:
            for etas_chunk in chunks:
                thetas = self.model.convert_etas_to_thetas(etas=etas_chunk)
                patients_inputs = (
                    self.model.convert_thetas_to_model_parameters_all_patients(
                        theta=thetas
                    )
                )
                # Simulate model
                predictions_chunk, _ = self.model.predict_all_patients(
                    inputs=patients_inputs
                )
                predictions.append(predictions_chunk)
                pbar.update(etas_chunk.shape[0])
        population_predictions = torch.cat(predictions, dim=0)
        self.cached_population_predictions = population_predictions
        return population_predictions

    def get_population_predictions(self, nb_samples: int):
        """
        Sample from the POPULATION distribution (NOT the conditional one), simulates the model and return
        the predictions. Reads from the cache if any
        """
        if (
            self.cached_population_predictions is not None
            and self.cached_population_predictions.shape[0] >= nb_samples
        ):
            return self.cached_population_predictions[:nb_samples]
        else:
            return self.simulate_population_samples(nb_samples)

    def compute_population_diagnostics(
        self,
        nb_samples: int = 100,
        vpc_nb_bins=10,
        vpc_quantiles=[0.05, 0.5, 0.95],
        vpc_precision=0.95,
    ):
        """
        A convenient helper to compute all population diagnostics: PWRES, NPDE and VPC
        """
        self.compute_population_residuals(nb_samples=nb_samples)
        self.compute_vpc(
            nb_samples=nb_samples,
            nb_bins=vpc_nb_bins,
            quantiles=vpc_quantiles,
            precision=vpc_precision,
        )

    def compute_population_residuals(
        self, nb_samples: int = 100
    ) -> pa.typing.DataFrame[WeightedResidualsSchema]:
        """Compute PWRES and NPDE from the same simulated population.

        PWRES_i = L_i^(-1) (y_i - E(f_i)), where L_i L_i^T = V_i
        and V_i is the covariance matrix of the model-predicted observations
        (predictive covariance).

        The covariance of observations is decomposed into two contributions: the
        variation between individual profiles and the residual-error contribution
        (which is diagonal because of the independent noise assumption):

        V_i = Cov(f_i) + diag(E(g_i^2))

        where f_i are the model predictions for patient i: f(t_ij, theta_i)
        and g_i^2 are the residual-error variances.

        Why go through all this trouble? To remove the within-patient correlation between measurements.

        NPDE ranks observed PWRES against noisy simulations transformed with the
        same mean E(f_i) and Cholesky factor L_i, then applies the normal inverse CDF.

        Returns:
            A dataframe with one row per observation and diagnostic, identified
            by residual_type ("pwres" or "npde"). Also stored in population_residuals.
            The simulated mean predictions E(f_i) used for centering are stored in
            population_mean_predictions_df.
        """
        if nb_samples < 2:
            raise ValueError("Population diagnostics require at least two simulations.")
        if self.model.data.full_obs.survival_outputs is not None:
            raise ValueError(
                "Population diagnostics currently support continuous observations only."
            )
        simulated_tensor = self.get_population_predictions(nb_samples)
        # Compute the error variance given the prescribed error model
        variance = compute_error_variance(
            observations=self.model.data.full_obs,
            predictions=simulated_tensor,
            residual_error=self.model.residual_var,
            min_variance=self.model.config.residual_min_variance,
        )
        # Add noise to the predictions for NPDE
        noisy_predictions = add_predictive_error(
            observations=self.model.data.full_obs,
            predictions=simulated_tensor,
            residual_error=self.model.residual_var,
            min_variance=self.model.config.residual_min_variance,
        )
        normal_dist = torch.distributions.Normal(
            simulated_tensor.new_tensor(0.0), simulated_tensor.new_tensor(1.0)
        )

        residuals_list = []
        mean_predictions_list = []

        for i, patient_id in enumerate(
            self.model.data.full_obs.obs_index.id.ref_values
        ):
            this_patient_rows = self.model.data.full_obs.obs_index.id.index_values == i
            this_patient_sim = simulated_tensor[:, this_patient_rows]
            # Discard replicates with non-finite predictions for this patient (e.g. failed simulations or NaN or Inf values)
            valid_replicates = torch.isfinite(this_patient_sim).all(dim=1)
            this_patient_data = this_patient_sim[valid_replicates]
            nb_valid = int(valid_replicates.sum())
            if nb_valid < 2:
                raise ValueError(
                    f"Less than two finite simulated replicates for {patient_id}."
                )
            observations = self.model.data.individual_observations[patient_id]
            mean_patient = this_patient_data.mean(dim=0)
            mean_predictions_list.append(
                pd.DataFrame(
                    {
                        "id": patient_id,
                        "time": observations.obs_index.time.raw_values,
                        "output_name": observations.obs_index.output_name.raw_values,
                        "predicted_value": mean_patient.detach().cpu().numpy(),
                    }
                )
            )
            centered = this_patient_data - mean_patient
            variance_patient = centered.T @ centered / (nb_valid - 1)
            variance_patient += torch.diag(
                variance[:, this_patient_rows][valid_replicates].mean(dim=0)
            )
            if not torch.isfinite(variance_patient).all():
                raise ValueError(f"Non-finite predictive covariance for {patient_id}.")

            # Scale jitter to each measurement's predictive variance for stability.
            jitter = torch.diag(variance_patient.diagonal() * 1e-6)
            L = torch.linalg.cholesky(variance_patient + jitter)

            # Center and decorrelate the observations
            pwres_patient = torch.linalg.solve_triangular(
                L,
                (observations.obs_values.unsqueeze(0) - mean_patient).T,
                upper=False,
            ).T
            # Center and decorrelate the simulated noisy predictions
            simulated_pwres = torch.linalg.solve_triangular(
                L,
                (
                    noisy_predictions[:, this_patient_rows][valid_replicates]
                    - mean_patient
                ).T,
                upper=False,
            ).T
            # The indicator function of whether each decorrelated simulated value is
            # at or below the decorrelated observation
            is_below_obs = (simulated_pwres <= pwres_patient).to(simulated_tensor.dtype)
            # By averaging over all replicates, we get the empirical CDF of the simulated values evaluated at the
            # observed values.
            # These should be uniform on [0, 1] across observations if each observation is a realization of
            # the simulated distribution, i.e. if the model is correct (that's the probability integral transform)
            empirical_cdf = is_below_obs.mean(dim=0)
            # Map the CDF values to the N(0, 1) space using the standard normal ICDF
            # Why clamp? Because if an observation is either below or above all simulations, it will produce an
            # infinite ICDF value
            # Keep the ICDF finite for NPDE, including when there are only two draws.
            eps = 0.5 / nb_valid
            npde_patient = normal_dist.icdf(empirical_cdf.clamp(min=eps, max=1.0 - eps))
            for residual_type, values in (
                ("pwres", pwres_patient.squeeze(0)),
                ("npde", npde_patient),
            ):
                residuals_list.append(
                    pd.DataFrame(
                        {
                            "id": patient_id,
                            "time": observations.obs_index.time.raw_values,
                            "output_name": observations.obs_index.output_name.raw_values,
                            "residual_value": values.detach().cpu().numpy(),
                            "residual_type": residual_type,
                        }
                    )
                )
        self.population_residuals = WeightedResidualsSchema.validate(
            pd.concat(residuals_list, ignore_index=True)
        )
        self.population_mean_predictions_df = pd.concat(
            mean_predictions_list, ignore_index=True
        )
        return self.population_residuals

    def compute_shrinkage(self, nb_samples: int = 50) -> None:

        if not hasattr(self.sampler, "map"):
            self.sampler.run_sampler(nb_samples=nb_samples)
        assert self.sampler.map is not None

        map_etas = self.sampler.map.eta_samples.squeeze(0)

        eta_sd = torch.std(map_etas, dim=0, unbiased=True)
        omega_sd = torch.sqrt(torch.diag(self.model.omega_pop))

        shrinkage = 1 - eta_sd / omega_sd

        self.shrinkage = shrinkage

    def report_shrinkage(self, nb_samples: int = 50) -> None:
        self.compute_shrinkage(nb_samples=nb_samples)
        parameter_names = self.model.random_effect_names
        shrinkage_percent = self.shrinkage.detach().cpu().numpy() * 100
        shrinkage_df = pd.DataFrame(
            [shrinkage_percent],
            columns=parameter_names,
            index=["shrinkage(%)"],
        )
        return shrinkage_df

    def compute_vpc(
        self,
        nb_samples: int = 100,
        nb_bins: int = 10,
        quantiles: list[float] = [0.05, 0.5, 0.95],
        precision: float = 0.95,
    ) -> None:
        """Population VPC: random effects are drawn from N(0, Omega) for each patient."""
        simulated_tensor = self.get_population_predictions(nb_samples)
        # Add residual noise to the predictions
        noisy_predictions = add_predictive_error(
            observations=self.model.data.full_obs,
            predictions=simulated_tensor,
            residual_error=self.model.residual_var,
            min_variance=self.model.config.residual_min_variance,
        )
        # One copy of the observed data per simulated replicate
        obs_df = self.model.data.full_obs.to_pandas()
        nb_replicates = noisy_predictions.shape[0]
        df = pd.concat([obs_df] * nb_replicates, ignore_index=True)
        df["batch_id"] = np.repeat(np.arange(nb_replicates), len(obs_df))
        df["simulated_value_with_noise"] = (
            noisy_predictions.detach().cpu().numpy().reshape(-1)
        )
        all_vpc_records = []
        quantiles_arr = np.asarray(quantiles)

        for output_name in self.model.input_params.continuous_output_names:
            df_output = df[df["output_name"] == output_name]
            bin_labels, bin_edges = pd.cut(
                df_output["time"].astype("float"),
                bins=nb_bins,
                include_lowest=True,
                labels=False,
                retbins=True,
            )
            df_output.insert(1, "bin", bin_labels)

            default_centers = pd.Series(
                0.5 * (bin_edges[:-1] + bin_edges[1:]), index=range(nb_bins)
            )
            bin_centers = (
                df_output.loc[df_output["batch_id"] == 0]
                .groupby("bin")["time"]
                .median()
                .reindex(range(nb_bins))
                .fillna(default_centers)
            )

            q_obs = (
                df_output.loc[df_output["batch_id"] == 0]
                .groupby("bin")["value"]
                .quantile(quantiles_arr)
                .rename("q_obs")
            )
            q_obs.index.names = ["bin", "quantile"]

            pred_q_batch = df_output.groupby(["bin", "batch_id"])[
                "simulated_value_with_noise"
            ].quantile(quantiles_arr)
            pred_q_batch.index.names = ["bin", "batch_id", "quantile"]
            pred_median = (
                pred_q_batch.groupby(["bin", "quantile"])
                .quantile(0.5)
                .rename("pred_median")
            )
            pred_lower = (
                pred_q_batch.groupby(["bin", "quantile"])
                .quantile(1 - precision)
                .rename("pred_lower")
            )
            pred_upper = (
                pred_q_batch.groupby(["bin", "quantile"])
                .quantile(precision)
                .rename("pred_upper")
            )

            df_q = pd.concat(
                [q_obs, pred_median, pred_lower, pred_upper], axis=1
            ).reset_index()
            df_q["bin_center"] = df_q["bin"].map(bin_centers)
            df_q["output_name"] = output_name

            all_vpc_records.append(df_q)

        vpc_df = pd.concat(all_vpc_records, ignore_index=True)
        self.vpc = vpc_df

    def compute_log_likelihood_importance_sampling(
        self, nb_proposal_samples: int = 100
    ) -> None:
        if not hasattr(self.sampler, "samples"):
            raise ValueError(
                "The conditional distribution has not yet been sampled from. Use `sample_conditional_distribution` first."
            )
        self.importance_sampler.fit_student_t_proposal(
            conditional_samples=self.sampler.total_samples
        )
        self.importance_sampler.compute_likelihood(nb_samples=nb_proposal_samples)

    def compute_log_likelihood_around_estimates(
        self, nb_points: int = 11, relative_width: float = 0.2
    ) -> None:
        """Each parameter of the model state (the scale SAEM works on) is moved on a
        window of +- relative_width * scale, the others being fixed, with scale as
        defined in state_parameters. At each point, the
        complete log-likelihood is averaged over the conditional samples (phi_i fixed)
        and summed over patients: sum_i mean_m log p(y_i, phi_i^(m); theta)
        """
        if not hasattr(self.sampler, "samples"):
            raise ValueError(
                "The conditional distribution has not yet been sampled from. Use `sample_conditional_distribution` first."
            )
        samples = self.sampler.total_samples
        gaussian_params = self.model.convert_etas_to_gaussian_all_patients(
            samples.eta_samples
        )

        def mean_complete_log_likelihood(state):
            return (
                complete_log_likelihood(
                    self.model, state, gaussian_params, samples.predictions
                )
                .mean(dim=0)
                .sum()
                .item()
            )

        estimates = self.model.current_params
        precision = torch.linalg.inv(estimates.omega)
        log_likelihood_at_estimates = mean_complete_log_likelihood(estimates)
        rows = []
        for name, (field, position, scale) in state_parameters(self.model).items():
            estimate = state_value(estimates, field, position)
            lowest_shift, highest_shift = -np.inf, np.inf
            if field.endswith("variance"):
                lowest_shift = -estimate
            elif field == "omega":
                row, col = position
                reach = torch.sqrt(precision[row, row] * precision[col, col]).item()
                if row == col:
                    lowest_shift = -1 / reach
                else:
                    lowest_shift = -1 / (reach + precision[row, col].item())
                    highest_shift = 1 / (reach - precision[row, col].item())
            width_below = min(relative_width * scale, -0.9 * lowest_shift)
            width_above = min(relative_width * scale, 0.9 * highest_shift)
            for offset in np.linspace(-1.0, 1.0, nb_points):
                shift = offset * (width_below if offset < 0 else width_above)
                state = shifted_state(estimates, field, position, shift)
                if state is None:  # Omega not positive definite or variance <= 0
                    continue
                rows.append(
                    {
                        "parameter": name,
                        "value": estimate + shift,
                        "complete_log_likelihood": mean_complete_log_likelihood(state),
                        "estimate": estimate,
                        "log_likelihood_at_estimates": log_likelihood_at_estimates,
                        "lowest_valid_value": estimate + lowest_shift,
                        "highest_valid_value": estimate + highest_shift,
                    }
                )
        self.log_likelihood_around_estimates = pd.DataFrame(rows)

    def compute_score_samples(
        self, relative_step: float = 1e-3
    ) -> tuple[torch.Tensor, list[str]]:
        """Score g_ik(m) = d/d theta_k log p(y_i, phi_i(m); theta) at the estimates,
        by finite differences, per (sample m, patient i, parameter k), theta being
        the parameters of the model state (the scale SAEM works on).
        """
        samples = self.sampler.total_samples
        gaussian_params = self.model.convert_etas_to_gaussian_all_patients(
            samples.eta_samples
        )
        parameters = state_parameters(self.model)
        scores = []
        for field, position, scale in parameters.values():
            step = relative_step * scale
            log_likelihoods = []
            for sign in (1, -1):
                state = shifted_state(
                    self.model.current_params, field, position, sign * step
                )
                if state is None:  # Omega not positive definite or variance <= 0
                    log_likelihoods.append(
                        torch.full(
                            gaussian_params.shape[:2],
                            torch.nan,
                            device=device,
                            dtype=default_dtype,
                        )
                    )
                else:
                    log_likelihoods.append(
                        complete_log_likelihood(
                            self.model, state, gaussian_params, samples.predictions
                        )
                    )
            scores.append((log_likelihoods[0] - log_likelihoods[1]) / (2 * step))
        return torch.stack(scores, dim=-1), list(parameters)

    def independent_score_samples(self, scores: torch.Tensor) -> torch.Tensor:
        """Mean score per MCMC chain: the chains are independent, the samples of one chain
        are not. With a single chain, the samples themselves, with a warning."""
        nb_chains = self.sampler.samples[0].eta_samples.shape[0]
        if nb_chains > 1:
            return scores.reshape(-1, nb_chains, *scores.shape[1:]).mean(dim=0)
        warnings.warn(
            "Only one MCMC chain: the conditional samples are correlated, so the noise of the score is underestimated and the normalized score is overestimated. Increase nb_chains."
        )
        if scores.shape[0] < 2:
            raise ValueError(
                "At least 2 conditional samples per patient are needed to compute the score."
            )
        return scores

    def compute_normalized_scores(self, relative_step: float = 1e-3) -> None:
        """sum_i mean_m g_ik(m) normalized by its noise, estimated from the spread between MCMC chains:
        z_k = sum_i mean_c gbar_ick / sqrt(sum_i var_c(gbar_ick) / C), where gbar_ick is the mean
        score of patient i in chain c and C the number of chains, which should follow N(0, 1) at the optimum.
        """
        if not hasattr(self.sampler, "samples"):
            raise ValueError(
                "The conditional distribution has not yet been sampled from. Use `sample_conditional_distribution` first."
            )
        scores, names = self.compute_score_samples(relative_step)
        independent_scores = self.independent_score_samples(scores)

        total_score = independent_scores.mean(dim=0).sum(dim=0)  # g_k
        score_sd = torch.sqrt(
            independent_scores.var(dim=0).sum(dim=0) / independent_scores.shape[0]
        )

        self.normalized_scores = pd.DataFrame(
            {
                "total_score": total_score.cpu().numpy(),
                "z_score": (total_score / score_sd).cpu().numpy(),
            },
            index=names,
        )

    def compute_mean_hessians(
        self, relative_step: float = 1e-3
    ) -> tuple[torch.Tensor, list[str]]:
        """Hessian of log p(y_i, phi_i; theta) at the estimates, by second-order
        finite differences, per (patient i, parameter k, parameter l), on the internal scale.
        """
        samples = self.sampler.total_samples
        gaussian_params = self.model.convert_etas_to_gaussian_all_patients(
            samples.eta_samples
        )
        parameters = state_parameters(self.model)
        names = list(parameters)
        steps = [relative_step * scale for _, _, scale in parameters.values()]

        def mean_complete_log_likelihood_at(shifts: dict[int, float]) -> torch.Tensor:
            state = self.model.current_params
            for k, sign in shifts.items():
                field, position, _ = parameters[names[k]]
                state = shifted_state(state, field, position, sign * steps[k])
                if (
                    state is None
                ):  # Omega not positive definite or variance <= 0 : then we define a NaN state
                    return torch.full(
                        (self.model.nb_patients,),
                        torch.nan,
                        device=device,
                        dtype=default_dtype,
                    )
            return complete_log_likelihood(
                self.model, state, gaussian_params, samples.predictions
            ).mean(dim=0)

        is_in_random_effects_term = [
            field in ("beta", "omega") for field, _, _ in parameters.values()
        ]
        hessians = torch.zeros(
            self.model.nb_patients,
            len(names),
            len(names),
            device=device,
            dtype=default_dtype,
        )
        at_estimates = mean_complete_log_likelihood_at({})  # without-shift reference
        for k in range(len(names)):
            hessians[:, k, k] = (
                mean_complete_log_likelihood_at({k: 1})
                - 2 * at_estimates
                + mean_complete_log_likelihood_at({k: -1})
            ) / steps[k] ** 2
            for j in range(k):
                if (
                    is_in_random_effects_term[k] != is_in_random_effects_term[j]
                ):  # p(y_i, phi_i) = p(phi_i)p(y_i|phi_i) and the first terms depends on (beta, omega), the second on (MI, sigma²)
                    continue
                hessians[:, k, j] = hessians[:, j, k] = (
                    mean_complete_log_likelihood_at({k: 1, j: 1})
                    - mean_complete_log_likelihood_at({k: 1, j: -1})
                    - mean_complete_log_likelihood_at({k: -1, j: 1})
                    + mean_complete_log_likelihood_at({k: -1, j: -1})
                ) / (4 * steps[k] * steps[j])
        return hessians, names

    def compute_fisher_information_matrix(
        self, score_relative_step: float = 1e-3, hessian_relative_step: float = 1e-3
    ) -> None:
        """Observed Fisher information by Louis' formula, on the internal scale:
        I = - sum_i (mean_m H_i(m) + cov_m(g_i(m))), standard errors se_k = sqrt((I^-1)_kk).
        """
        if not hasattr(self.sampler, "samples"):
            raise ValueError(
                "The conditional distribution has not yet been sampled from. Use `sample_conditional_distribution` first."
            )

        scores, names = self.compute_score_samples(score_relative_step)
        mean_hessians, _ = self.compute_mean_hessians(hessian_relative_step)

        mean_scores = scores.mean(dim=0)
        centered_scores = scores - mean_scores
        score_covariances = (
            centered_scores.permute(1, 2, 0)
            @ centered_scores.permute(1, 0, 2)
            / scores.shape[0]
        )
        information = -(mean_hessians + score_covariances).sum(dim=0)
        if not torch.isfinite(information).all():
            raise ValueError(
                "The Fisher information could not be computed: a finite-difference step leaves the domain of the parameters (Omega not positive definite or residual variance <= 0)."
            )
        self.fisher_information_matrix = pd.DataFrame(
            information.cpu().numpy(), index=names, columns=names
        )
        diagonal = torch.diagonal(information)
        without_information = [
            names[k] for k in torch.nonzero(diagonal == 0).flatten().tolist()
        ]
        if without_information:
            raise ValueError(
                f"The Fisher information matrix has a zero diagonal for {', '.join(without_information)}: the data carry no information on these parameters, so the standard errors are not available."
            )
        scales = torch.sqrt(diagonal.abs())
        eigenvalues, eigenvectors = torch.linalg.eigh(
            information / (scales[:, None] * scales[None, :])
        )
        if torch.isnan(eigenvalues).any() and not smoke_test:
            raise ValueError(
                "The eigenvalues of the Fisher information matrix could not be computed, so the standard errors are not available."
            )
        if eigenvalues.min() <= 0 and not smoke_test:
            weights = (eigenvectors[:, eigenvalues <= 0] ** 2).sum(dim=1)
            most_involved = [
                names[k]
                for k in torch.argsort(weights, descending=True)[:5]
                if weights[k] >= min(0.25, weights.max())
            ]
            raise ValueError(
                "The Fisher information matrix is not positive definite: the estimates are not at an interior maximum of the likelihood, so the standard errors are not available. Possible causes: SAEM has not converged, there are too few conditional samples, or a parameter cannot be estimated from the data (for example a correlation close to 1 or -1 in Omega). "
                f"Parameters most involved in the directions of negative curvature: {', '.join(most_involved)}."
            )
        covariance = torch.linalg.inv(information)
        standard_errors = torch.sqrt(torch.diagonal(covariance))
        newton_step = covariance @ mean_scores.sum(dim=0)

        independent_scores = self.independent_score_samples(scores)
        centered_independent_scores = independent_scores - independent_scores.mean(
            dim=0
        )
        nb_independent = independent_scores.shape[0]
        total_score_covariance = (
            centered_independent_scores.permute(1, 2, 0)
            @ centered_independent_scores.permute(1, 0, 2)
        ).sum(dim=0) / ((nb_independent - 1) * nb_independent)
        newton_step_sd = torch.sqrt(
            torch.diagonal(covariance @ total_score_covariance @ covariance)
        )

        estimates = torch.tensor(
            [
                state_value(self.model.current_params, field, position)
                for field, position, _ in state_parameters(self.model).values()
            ],
            device=device,
            dtype=default_dtype,
        )

        self.standard_errors = pd.DataFrame(
            {
                "estimate": estimates.cpu().numpy(),
                "se": standard_errors.cpu().numpy(),
                "distance_to_maximum": (newton_step / standard_errors).cpu().numpy(),
                "distance_to_maximum_sd": (newton_step_sd / standard_errors)
                .cpu()
                .numpy(),
            },
            index=names,
        )

    def compute_estimation_verdict(
        self,
        max_distance: float = 1.0,
        max_normalized_score: float = 3.0,
        max_correlation: float = 0.95,
    ) -> None:
        # Recompute the score and the Fisher information matrix from the current conditional samples
        self.fisher_information_matrix = None
        self.standard_errors = None
        self.compute_normalized_scores()
        fisher_information_error = None
        try:
            self.compute_fisher_information_matrix()
        except ValueError as error:
            fisher_information_error = str(error)

        advice = "Run SAEM with more iterations or more MCMC transitions per iteration, or start from other initial values."
        # Parameters whose score is too far from zero to be explained by sampling noise
        z_scores = self.normalized_scores["z_score"]
        far_from_zero = list(z_scores.index[z_scores.abs() > max_normalized_score])

        # Largest correlation between two random effects: close to 1, Omega cannot be inverted
        omega = self.model.current_params.omega
        standard_deviations = torch.sqrt(torch.diagonal(omega))
        correlations = omega / (
            standard_deviations[:, None] * standard_deviations[None, :]
        )
        correlations = torch.tril(correlations, diagonal=-1).abs()
        row, col = divmod(int(torch.argmax(correlations)), omega.shape[0])
        largest_correlation = correlations[row, col].item()

        too_far, imprecise = [], []
        if self.standard_errors is not None:
            distance = self.standard_errors["distance_to_maximum"]
            uncertainty = 1.96 * self.standard_errors["distance_to_maximum_sd"]
            too_far = list(distance.index[~(distance.abs() <= max_distance)])
            imprecise = list(
                distance.index[~(distance.abs() + uncertainty <= max_distance)]
            )

        # Case 1: estimates at the maximum, distance precisely known
        if self.standard_errors is not None and not too_far and not imprecise:
            self.estimation_verdict = (
                "reliable",
                f"The estimates are reliable: they are within {max_distance:g} standard error of the maximum likelihood, and the likelihood has the shape of a bell around them. The standard errors can be used.",
            )
        # Case 2: Omega close to singular
        elif largest_correlation >= max_correlation or (
            self.fisher_information_matrix is None and not far_from_zero
        ):
            names = self.model.random_effect_names
            self.estimation_verdict = (
                "model_too_rich",
                f"The model has too many parameters for the data: the correlation between the random effects of {names[row]} and {names[col]} is estimated at {largest_correlation:.2f}, so Omega is close to a matrix that cannot be inverted and the standard errors are not available. Remove a random effect or use more patients.",
            )
        # Case 3: an estimate too far from the maximum
        elif too_far:
            self.estimation_verdict = (
                "not_converged",
                f"SAEM has not converged: {', '.join(too_far)} are more than {max_distance:g} standard error away from the maximum likelihood, so the standard errors are not reliable. {advice}",
            )
        # Case 4: distance to the maximum too imprecise
        elif imprecise:
            self.estimation_verdict = (
                "not_conclusive",
                f"No conclusion: the estimates are computed within {max_distance:g} standard error of the maximum likelihood, but this distance is known too imprecisely for {', '.join(imprecise)}. Draw more conditional samples.",
            )
        # Case 5: score far from zero
        elif far_from_zero:
            self.estimation_verdict = (
                "not_converged",
                f"SAEM has not converged: the slope of the log-likelihood is not zero for {', '.join(far_from_zero)}, so the standard errors are not available. {advice}",
            )
        # Case 6: score close to zero, matrix not positive definite
        else:
            self.estimation_verdict = (
                "not_conclusive",
                f"No conclusion: the slope of the log-likelihood is close to zero, but the likelihood does not have the shape of a bell around the estimates. Draw more conditional samples; if the result stays the same, the standard errors cannot be obtained from the Fisher information matrix. {fisher_information_error}",
            )
