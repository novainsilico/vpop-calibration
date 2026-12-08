import textwrap
from matplotlib.offsetbox import AnchoredText
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import r2_score
import random as rand
import scipy.stats as stats
import pandera.pandas as pa
from vpop_calibration.pynlme.diagnostics import (
    ModelDiagnostics,
    WeightedResidualsSchema,
    ResidualType,
)
from vpop_calibration.model.gp import GP
from vpop_calibration.pynlme.utils import inverse_transform_param
from vpop_calibration.structural_model.gp import StructuralGp
from vpop_calibration.config import smoke_test
from vpop_calibration.utils import time_scale_and_label


class PlottingUtility:
    def __init__(self, diagnostics: ModelDiagnostics):
        self.model_diag = diagnostics

    def check_surrogate_validity_gp(
        self,
        scaling_indiv_plot: float = 3.0,
        scaling_2by2_plot: float = 2.0,
        n_columns: int = 3,
    ) -> tuple[dict, dict]:
        param_names = self.model_diag.model.descriptors
        gp_model_struct = self.model_diag.model.structural_model
        assert isinstance(
            gp_model_struct, StructuralGp
        ), "Posterior surrogate validity check only implemented for GP structural model."

        if not hasattr(self.model_diag.sampler, "map"):
            self.model_diag.sample_conditional_distribution()
        gp_model: GP = gp_model_struct.gp_model
        train_data = gp_model.data.full_df_raw[param_names].drop_duplicates()

        map_data = self.model_diag.sampler.map_parameters_df
        patients = self.model_diag.model.patients

        n_plots = len(param_names)
        n_cols = n_columns
        n_rows = int(np.ceil(n_plots / n_cols))

        fig1, axes1 = plt.subplots(
            n_rows,
            n_cols,
            squeeze=False,
            figsize=[scaling_indiv_plot * n_cols, scaling_indiv_plot * n_rows],
        )
        diagnostics = {}
        recommended_ranges = {}
        for k, param in enumerate(param_names):
            i, j = k // n_cols, k % n_cols
            train_samples = np.log(train_data[param])
            train_min, train_max = train_samples.min(axis=0), train_samples.max(axis=0)

            map_samples = np.log(map_data[param])
            flag_high = np.where(map_samples > train_max)[0]
            flag_low = np.where(map_samples < train_min)[0]
            recommend_low, recommend_high = train_min, train_max
            param_diagnostic = {}
            if flag_high.shape[0] > 0:
                param_diagnostic.update({"above": [patients[p] for p in flag_high]})
                recommend_high = map_samples.max()
            else:
                param_diagnostic.update({"above": None})
            if flag_low.shape[0] > 0:
                param_diagnostic.update({"below": [patients[p] for p in flag_low]})
                recommend_low = map_samples.min()
            else:
                param_diagnostic.update({"below": None})
            diagnostics.update({param: param_diagnostic})
            recommended_ranges.update(
                {
                    param: {
                        "low": f"{recommend_low:.2f}",
                        "high": f"{recommend_high:.2f}",
                        "log": True,
                    }
                }
            )

            ax = axes1[i, j]
            ax.hist([train_samples, map_samples], density=True)
            ax.axvline(train_min, linestyle="dashed", color="black")
            ax.axvline(train_max, linestyle="dashed", color="black")
            ax.set_title(f"{param}")

        fig2, axes2 = plt.subplots(
            n_plots,
            n_plots,
            squeeze=False,
            figsize=[scaling_2by2_plot * n_plots, scaling_2by2_plot * n_plots],
            sharex="col",
            sharey="row",
        )
        for k1, param1 in enumerate(param_names):
            train_samples_1 = np.log(train_data[param1])
            map_samples_1 = np.log(map_data[param1])
            for k2, param2 in enumerate(param_names):
                train_samples_2 = np.log(train_data[param2])
                map_samples_2 = np.log(map_data[param2])
                ax = axes2[k1, k2]
                if k1 != k2:
                    # param 1 is the row -> y axis
                    # param 2 is the column -> x axis
                    ax.scatter(train_samples_2, train_samples_1, alpha=0.5, s=1.0)
                    ax.scatter(map_samples_2, map_samples_1, s=5)
                if k2 == 0:
                    ax.set_ylabel(param1)
                if k1 == len(param_names) - 1:
                    ax.set_xlabel(param2)

        if not smoke_test:
            plt.tight_layout()
            plt.show()
        plt.close(fig1)
        plt.close(fig2)
        return diagnostics, recommended_ranges

    def map_estimates(
        self,
        facet_width: float = 5.0,
        facet_height: float = 4.0,
        time_unit: str | None = None,
    ) -> None:
        if not hasattr(self.model_diag.sampler, "map"):
            self.model_diag.sample_conditional_distribution()
        obs_vs_simulated = self.model_diag.sampler.map_predictions_df

        n_cols = self.model_diag.model.input_params.nb_continuous_outputs
        n_rows = self.model_diag.model.nb_protocols
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(facet_width * n_cols, facet_height * n_rows),
            squeeze=False,
        )
        xlabel, time_scale = time_scale_and_label(time_unit)
        cmap = plt.get_cmap("Spectral")
        colors = cmap(np.linspace(0, 1, self.model_diag.model.nb_patients))
        for output_index, output_name in enumerate(
            self.model_diag.model.input_params.continuous_output_names
        ):
            for protocol_index, protocol_arm in enumerate(
                self.model_diag.model.protocol_arms
            ):
                data_loop = obs_vs_simulated.loc[
                    (obs_vs_simulated["output_name"] == output_name)
                    & (obs_vs_simulated["protocol_arm"] == protocol_arm)
                ]
                if data_loop.shape[0] == 0:
                    pass
                ax = axes[protocol_index, output_index]
                ax.set_xlabel(xlabel)
                patients_protocol = data_loop["id"].drop_duplicates().to_list()
                for patient_ind in patients_protocol:
                    patient_num = self.model_diag.model.patients.index(patient_ind)
                    patient_data = data_loop.loc[data_loop["id"] == patient_ind]
                    time_vec = patient_data["time"].values / time_scale
                    sorted_indices = np.argsort(time_vec)
                    sorted_times = time_vec[sorted_indices]
                    obs_vec = patient_data["value"].values[sorted_indices]
                    pred_vec = patient_data["predicted_value"].values[sorted_indices]
                    ax.plot(
                        sorted_times,
                        obs_vec,
                        "+",
                        color=colors[patient_num],
                        linewidth=2,
                        alpha=0.6,
                    )
                    ax.plot(
                        sorted_times,
                        pred_vec,
                        "-",
                        color=colors[patient_num],
                        linewidth=2,
                        alpha=0.5,
                    )

                title = f"{output_name} in {protocol_arm}"
                ax.set_title(title)

        if not smoke_test:
            plt.tight_layout()
            plt.show()
        plt.close(fig)

    def individual_map_estimates(
        self,
        patient_num: int | None = None,
        facet_width: float = 5.0,
        facet_height: float = 4.0,
        verbose: bool = False,
    ) -> None:

        # Plot a random patient as default
        if patient_num is None:
            total_patient_num = self.model_diag.model.nb_patients
            patient_num = rand.randrange(total_patient_num)

        if not hasattr(self.model_diag.sampler, "map"):
            self.model_diag.sample_conditional_distribution()
        # Filter datasets for the selected patient
        obs_vs_simulated = self.model_diag.sampler.map_predictions_df

        patient_ind = self.model_diag.model.patients[patient_num]
        patient_data = obs_vs_simulated.loc[obs_vs_simulated["id"] == patient_ind]

        # Print patient parameters if verbose selected
        if verbose:
            patient_params = self.model_diag.sampler.map_parameters_df
            print(patient_params.loc[patient_params["id"] == patient_ind])

        # Initialize subplots
        n_cols = self.model_diag.model.input_params.nb_continuous_outputs
        n_rows = 1
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(facet_width * n_cols, facet_height * n_rows),
            squeeze=False,
        )
        fig.suptitle(f"Outputs for patient {patient_num}")

        # Initialize colormap according to outputs
        cmap = plt.get_cmap("brg")
        colors = cmap(
            np.linspace(0, 1, self.model_diag.model.input_params.nb_continuous_outputs)
        )

        for output_index, output_name in enumerate(
            self.model_diag.model.input_params.continuous_output_names
        ):
            # Filter dataset on current output
            data_output = patient_data.loc[patient_data["output_name"] == output_name]
            if data_output.shape[0] == 0:
                pass

            # Sort dataset w.r.t time
            time_vec = data_output["time"].to_numpy()
            sorted_indices = np.argsort(time_vec)
            sorted_times = time_vec[sorted_indices]

            ax = axes[0, output_index]
            ax.set_xlabel("Time")

            obs_vec = data_output["value"].values[sorted_indices]
            ax.plot(
                sorted_times,
                obs_vec,
                "+",
                color=colors[output_index],
                linewidth=2,
                alpha=0.6,
            )

            pred_vec = data_output["predicted_value"].values[sorted_indices]
            ax.plot(
                sorted_times,
                pred_vec,
                "-",
                color=colors[output_index],
                linewidth=2,
                alpha=0.5,
            )

            title = f"{output_name}"
            ax.set_title(title)

        if not smoke_test:
            plt.show()
            plt.tight_layout()

        plt.close(fig)

    def all_individual_map_estimates(
        self,
        n_rows: int = 1,
        n_cols: int = 5,
        n_patients_to_plot: int | None = None,
        facet_width: float = 5.0,
        facet_height: float = 4.0,
        randomize: bool = False,
    ) -> None:

        if not hasattr(self.model_diag.sampler, "map"):
            self.model_diag.sample_conditional_distribution()
        obs_vs_simulated = self.model_diag.sampler.map_predictions_df

        # Plot all patients by default
        if (
            n_patients_to_plot is None
            or n_patients_to_plot > self.model_diag.model.nb_patients
        ):
            n_patients_to_plot = self.model_diag.model.nb_patients

        print(
            f"There are {self.model_diag.model.nb_patients} patients in total. {n_patients_to_plot} will be plotted."
        )

        # Raise an error if too many patients for the grid
        if n_patients_to_plot > n_rows * n_cols:
            raise ValueError(
                f"{n_patients_to_plot} patients cannot be plotted in a {n_rows}x{n_cols} grid. Enter a n_patients_to_plot value under {n_rows * n_cols} or use a larger grid."
            )

        if randomize:
            ind_to_plot = rand.sample(
                range(self.model_diag.model.nb_patients), n_patients_to_plot
            )
        else:
            ind_to_plot = list(range(n_patients_to_plot))

        cmap = plt.get_cmap("brg")
        colors = cmap(
            np.linspace(0, 1, self.model_diag.model.input_params.nb_continuous_outputs)
        )

        # One plot for each output, containing all individual patients subplots for this output
        for output_index, output_name in enumerate(
            self.model_diag.model.input_params.continuous_output_names
        ):
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(facet_width * n_cols, facet_height * n_rows),
                squeeze=False,
            )
            fig.suptitle(f"Output: {output_name}")

            data_output = obs_vs_simulated.loc[
                obs_vs_simulated["output_name"] == output_name
            ]

            for k in range(0, n_patients_to_plot):
                # Change indexing from 1d to 2d
                i = k // n_cols
                j = k % n_cols
                ax = axes[i, j]
                ax.set_xlabel("Time")

                # Filter dataset for current patient
                patient_ind = self.model_diag.model.patients[ind_to_plot[k]]
                patient_data = data_output.loc[data_output["id"] == patient_ind]
                if patient_data.shape[0] == 0:
                    pass

                time_vec = patient_data["time"].to_numpy()
                sorted_indices = np.argsort(time_vec)
                sorted_times = time_vec[sorted_indices]

                obs_vec = patient_data["value"].values[sorted_indices]
                ax.plot(
                    sorted_times,
                    obs_vec,
                    "+",
                    color=colors[output_index],
                    linewidth=2,
                    alpha=0.6,
                )
                pred_vec = patient_data["predicted_value"].values[sorted_indices]
                ax.plot(
                    sorted_times,
                    pred_vec,
                    "-",
                    color=colors[output_index],
                    linewidth=2,
                    alpha=0.5,
                )

                title = f"patient {ind_to_plot[k]}"
                ax.set_title(title)
            if not smoke_test:
                plt.show()
                plt.tight_layout()

            plt.close(fig)

    def map_estimates_gof(
        self,
        facet_width: float = 8.0,
        facet_height: float = 8.0,
        tolerance_ribbon: str = "mean",
        tolerance_pct: int = 50,
    ) -> None:

        if not hasattr(self.model_diag.sampler, "map"):
            self.model_diag.sample_conditional_distribution()
        obs_vs_simulated = self.model_diag.sampler.map_predictions_df

        num_plots = self.model_diag.model.input_params.nb_continuous_outputs
        fig, axes = plt.subplots(
            1, num_plots, figsize=(facet_width * num_plots, facet_height), squeeze=False
        )

        fig.suptitle("Observed vs. simulated plot")

        for output_index, output_name in enumerate(
            self.model_diag.model.input_params.continuous_output_names
        ):
            ax = axes[0, output_index]
            gof_df = obs_vs_simulated.loc[
                (obs_vs_simulated["output_name"] == output_name)
            ]

            # Compute R² and RMSE
            r2 = r2_score(gof_df["value"], gof_df["predicted_value"])
            rmse = np.sqrt(np.mean((gof_df["value"] - gof_df["predicted_value"]) ** 2))
            metrics_text = f"$R^2 = {r2:.3f}$\n$RMSE= {rmse:.3f}$"

            # Plot (obs,pred) points
            ax.scatter(
                x=gof_df["value"],
                y=gof_df["predicted_value"],
                alpha=0.7,
                s=50,
                edgecolors="w",
            )

            # Plot tolerance interval
            all_vals = gof_df[["value", "predicted_value"]]
            min_val = all_vals.min().min()
            max_val = all_vals.max().max()

            margin = (max_val - min_val) * 0.05
            range_val = [min_val - margin, max_val + margin]

            match tolerance_ribbon:
                case "relative":
                    tol = [i * tolerance_pct / 100 for i in range_val]
                case "median":
                    tol = (
                        all_vals["value"].median()
                        * tolerance_pct
                        / 100
                        * np.ones_like(range_val)
                    )
                case "mean":
                    tol = (
                        all_vals["value"].mean()
                        * tolerance_pct
                        / 100
                        * np.ones_like(range_val)
                    )
                case _:
                    tol = np.zeros_like(range_val)
            lower_bound = [val - tolerance for val, tolerance in zip(range_val, tol)]
            upper_bound = [val + tolerance for val, tolerance in zip(range_val, tol)]

            ax.plot(range_val, range_val, color="red", linestyle="-", linewidth=1.5)
            ax.fill_between(
                range_val,
                lower_bound,
                upper_bound,
                color="grey",
                linestyle="--",
                linewidth=1.5,
                alpha=0.15,
                label=f"CI: {tolerance_pct} % {tolerance_ribbon}",
            )

            ax.set_xlim(range_val)
            ax.set_ylim(range_val)
            ax.grid(True, linestyle=":", alpha=0.6)

            ax.set_xlabel("observed", fontsize=12)
            ax.set_ylabel("simulated", fontsize=12)

            ax.text(
                0.95,
                0.05,
                metrics_text,
                transform=ax.transAxes,
                verticalalignment="bottom",
                horizontalalignment="right",
                bbox=dict(
                    boxstyle="round",
                    facecolor="white",
                    alpha=0.7,
                    edgecolor="lightgray",
                ),
                fontsize=11,
            )

            title = f"Output: {output_name}"
            ax.legend()
            ax.set_title(title)
            plt.tight_layout()

        if not smoke_test:
            plt.show()

        plt.close(fig)

    def weighted_residuals(
        self,
        res_type: ResidualType,
        facet_width: int = 10,
        facet_height: int = 10,
        time_unit: str | None = None,
    ) -> None:

        match res_type:
            case "pwres" | "npde":
                if self.model_diag.population_residuals is None:
                    print(
                        "No population residuals in cache. Calling compute_population_residuals() with default "
                        + "nb_samples=100. Call compute_population_residuals() directly to use another number of samples"
                    )
                    self.model_diag.compute_population_residuals()
                assert self.model_diag.population_residuals is not None
                wres_results = self.model_diag.population_residuals.loc[
                    self.model_diag.population_residuals["residual_type"] == res_type
                ]
                compare_to_pop_pred = True
            case "iwres":
                if self.model_diag.iwres is None:
                    self.model_diag.compute_iwres()
                assert self.model_diag.iwres is not None
                wres_results = self.model_diag.iwres
                compare_to_pop_pred = False
            case _:
                raise ValueError(f"Not implemented residual type: {res_type}")
        if compare_to_pop_pred:
            # Population residuals are centered on the simulated mean predictions E(f_i)
            assert self.model_diag.population_mean_predictions_df is not None
            comparison_df = self.model_diag.population_mean_predictions_df
        else:
            if not hasattr(self.model_diag.sampler, "map"):
                self.model_diag.sample_conditional_distribution()
            comparison_df = self.model_diag.sampler.map_predictions_df
        self.residual_values(
            res_df=wres_results,
            comparison=comparison_df,
            res_type=res_type,
            facet_height=facet_height,
            facet_width=facet_width,
            time_unit=time_unit,
        )

    def residual_values(
        self,
        res_df: pa.typing.DataFrame[WeightedResidualsSchema],
        comparison: pd.DataFrame,
        res_type: str,
        facet_width: int = 10,
        facet_height: int = 10,
        time_unit: str | None = None,
    ) -> None:

        fig, ax = plt.subplots(2, 2, figsize=(facet_width, facet_height))
        xlabel, time_scale = time_scale_and_label(time_unit)
        ## Histogram plot
        ax[0, 0].hist(
            res_df["residual_value"],
            bins=30,
            density=True,
            alpha=0.6,
            color="skyblue",
            edgecolor="black",
        )
        mu, std = 0, 1
        x = np.linspace(
            min(res_df["residual_value"]), max(res_df["residual_value"]), 100
        )
        p = stats.norm.pdf(x, mu, std)
        ax[0, 0].plot(x, p, "r", linewidth=2, label=r"$\mathcal{N}(0,1)$")
        ax[0, 0].set_title(f"{res_type.upper()} distribution")
        ax[0, 0].set_xlabel("Residual values")
        ax[0, 0].set_ylabel("Density")
        ax[0, 0].legend()

        ## Q-Q plot
        stats.probplot(res_df["residual_value"], dist="norm", plot=ax[1, 0])
        ax[1, 0].set_title(f"{res_type.upper()} Q-Q Plot")

        ## Plot vs. time
        ax[0, 1].grid(True, linestyle="--", alpha=0.6, which="both")
        ax[0, 1].set_facecolor("#fdfdfd")
        ax[0, 1].scatter(
            res_df["time"] / time_scale,
            res_df["residual_value"],
            alpha=0.5,
            color="#2c3e50",
            edgecolors="white",
            s=45,
            zorder=3,
        )
        ax[0, 1].axhline(y=0, color="black", linestyle="-", linewidth=1.5, zorder=4)
        ax[0, 1].axhline(
            y=1.96,
            color="#e74c3c",
            linestyle="--",
            linewidth=1.3,
            label=r"95% CI Limit ($\pm 1.96$)",
        )
        ax[0, 1].axhline(y=-1.96, color="#e74c3c", linestyle="--", linewidth=1.3)
        ax[0, 1].set_xlabel(xlabel, fontsize=12)
        ax[0, 1].set_ylabel("Weighted Residual (Standard Deviations)", fontsize=12)
        ax[0, 1].set_ylim(
            -1.1 * max(abs(res_df["residual_value"])),
            1.1 * max(abs(res_df["residual_value"])),
        )
        ax[0, 1].legend(
            loc="upper right", frameon=True, facecolor="white", framealpha=0.9
        )
        ax[0, 1].set_title(f"{res_type.upper()} vs. Time")

        ## Plot vs. predictions

        # Merge WRES with predictions, matching patientID, output and time
        vs_pred_plot_df = pd.merge(
            res_df,
            comparison[["id", "output_name", "time", "predicted_value"]],
            on=["id", "output_name", "time"],
        )

        wres_to_plot = vs_pred_plot_df["residual_value"]
        pred_to_plot = vs_pred_plot_df["predicted_value"]
        ax[1, 1].set_facecolor("#fdfdfd")
        ax[1, 1].scatter(
            pred_to_plot,
            wres_to_plot,
            alpha=0.5,
            color="#2c3e50",
            edgecolors="white",
            s=45,
            zorder=3,
        )
        ax[1, 1].axhline(y=0, color="black", linestyle="-", linewidth=1.5, zorder=4)
        ax[1, 1].axhline(
            y=1.96,
            color="#e74c3c",
            linestyle="--",
            linewidth=1.3,
            label=r"95% CI Limit ($\pm 1.96$)",
        )
        ax[1, 1].axhline(y=-1.96, color="#e74c3c", linestyle="--", linewidth=1.3)

        ax[1, 1].set_xlabel("Predictions")

        ax[1, 1].set_ylabel("Weighted Residual (Standard Deviations)")
        ax[1, 1].set_ylim(-1.1 * max(abs(wres_to_plot)), 1.1 * max(abs(wres_to_plot)))
        ax[1, 1].legend(
            loc="upper right", frameon=True, facecolor="white", framealpha=0.9
        )
        ax[1, 1].set_title(f"{res_type.upper()} vs. Predictions")

        plt.tight_layout()

        if not smoke_test:
            plt.show()

        plt.close(fig)

    def map_vs_covariates(self, additional_covariates=[]):
        if not hasattr(self.model_diag.sampler, "map"):
            raise Exception("Call sample_conditional_distribution() first")
        # Get MAP estimates and input covariates for descriptors
        model = self.model_diag.model
        betas = model.population_betas.detach().cpu().numpy()
        map_params = self.model_diag.sampler.map_parameters_df
        input_df = model.data.patients_df.rename({"id": "id_ref"}, axis="columns")

        assert map_params is not None

        patients = pd.merge(map_params, input_df, on="id_ref", suffixes=("", "_input"))

        # Get covariate and random-effect parameter names and counts
        cov_names = set(model.effect_covariate_names + additional_covariates)
        cov_names = list(set.intersection(cov_names, set(patients.columns)))
        random_effect_names = model.random_effect_names
        nb_random_effects = model.nb_random_effects
        cov_nb = len(cov_names)

        assert (
            cov_nb != 0 and nb_random_effects != 0
        ), "Model needs to have at least one covariate and one random-effect parameter to plot MAP against covariates."

        n_cols = 3
        n_rows = (nb_random_effects * cov_nb + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = np.atleast_1d(axes).flatten()

        for i in range(len(cov_names)):
            cov_name = cov_names[i]
            cov_vals = patients.get(cov_name)
            for j in range(len(random_effect_names)):
                random_effect_name = random_effect_names[j]
                random_effect = model.input_params.random_effect_parameters[
                    random_effect_name
                ]
                ax = axes[j + i * nb_random_effects]
                map = patients.get(random_effect_name)
                phi_ref = betas[model.beta_names.index(random_effect_name)]
                slope = 0.0
                for c, cov in (random_effect.covariate_effects or {}).items():
                    coef = betas[model.beta_names.index(cov.coef_name)]
                    if c == cov_name:
                        slope = coef
                    else:
                        phi_ref += coef * patients[c].median()

                x = np.linspace(cov_vals.min(), cov_vals.max(), 100)
                ax.plot(
                    x,
                    inverse_transform_param(
                        phi_ref + slope * x, random_effect.constraint
                    ),
                    linestyle="--",
                    color="green",
                    label="Typical value\n(other covariates at median)",
                )
                # a dummy categorical test: if a variable has 5 of fewer values, then it's probably a categorical
                if len(cov_vals.unique()) <= 5:
                    data = [
                        patients.loc[cov_vals == key, random_effect_name]
                        for key in cov_vals.unique()
                    ]
                    ax.boxplot(data, positions=cov_vals.unique(), label="MAP estimates")
                else:
                    ax.plot(
                        cov_vals,
                        map,
                        marker="+",
                        markersize=12,
                        linestyle="",
                        label="MAP estimates",
                    )

                    ### Add Pearson correlation
                    correlations = pd.DataFrame(
                        {"map": map, "covariate": cov_vals}
                    ).corr(method="pearson")
                    map_cov_corr = correlations["map"]["covariate"]

                    anchored_text = AnchoredText(
                        f"Pearson r: {map_cov_corr:.2f}", loc=1
                    )
                    ax.add_artist(anchored_text)

                ax.set_title(f"{random_effect_name} as a function of {cov_name}")
                ax.set_xlabel(f"{cov_name} (covariate)")
                ax.set_ylabel(f"{random_effect_name} (MAP)")
                ax.legend(fontsize="small", loc=2)
        if not smoke_test:
            plt.tight_layout()
            plt.show()
        plt.close(fig)

    def vpc(
        self,
        facet_width: int = 10,
        facet_height: int = 6,
        time_unit: str | None = None,
    ):

        if self.model_diag.vpc is None:
            print(
                "No VPC in cache. Calling compute_vpc() with default quantiles, precision and nb_bins. "
                + "Call compute_vpc() directly to use other settings"
            )
            self.model_diag.compute_vpc()

        vpc_df = self.model_diag.vpc
        assert vpc_df is not None

        median_color = "#D389C9"
        outer_color = "#5b9bd5"
        outside_color = "#e60000"

        output_names = vpc_df["output_name"].unique()
        nb_outputs = len(output_names)
        fig, axes = plt.subplots(
            1, nb_outputs, figsize=(facet_width, facet_height), squeeze=False
        )

        xlabel, time_scale = time_scale_and_label(time_unit)

        for i, output_name in enumerate(output_names):
            ax = axes[0, i]
            df_output = vpc_df[vpc_df["output_name"] == output_name]

            ax.grid(True, linestyle="--", alpha=0.3, which="both")
            ax.set_facecolor("#fdfdfd")

            for q, df_q in df_output.groupby("quantile"):
                df_q = df_q.sort_values("bin_center")

                x = df_q["bin_center"].to_numpy() / time_scale
                q_obs = df_q["q_obs"].to_numpy()
                pred_median = df_q["pred_median"].to_numpy()
                pred_lower = df_q["pred_lower"].to_numpy()
                pred_upper = df_q["pred_upper"].to_numpy()

                is_median = np.isclose(q, 0.5)
                color = median_color if is_median else outer_color

                ax.plot(x, q_obs, color="#033a0d", linestyle="--", linewidth=1)
                ax.plot(x, pred_median, color=color, linestyle="-", linewidth=1)

                ax.fill_between(x, pred_lower, pred_upper, color=color, alpha=0.15)

                above = q_obs > pred_upper
                below = q_obs < pred_lower
                ax.fill_between(
                    x,
                    pred_upper,
                    q_obs,
                    where=above,
                    color=outside_color,
                    interpolate=True,
                    alpha=0.5,
                )
                ax.fill_between(
                    x,
                    pred_lower,
                    q_obs,
                    where=below,
                    color=outside_color,
                    interpolate=True,
                    alpha=0.5,
                )

            ax.set_xlabel(xlabel)
            ax.set_ylabel("Observation")
            ax.set_title(f"VPC: {output_name}")
            if i == 0:
                legend_handles = [
                    Line2D([0], [0], color=median_color, lw=1.5, label="Median"),
                    Line2D(
                        [0], [0], color=outer_color, lw=1.5, label="Other quantiles"
                    ),
                    Line2D([0], [0], color="gray", lw=1.2, ls="--", label="Empirical"),
                    Line2D([0], [0], color="gray", lw=1.2, ls="-", label="Prediction"),
                    Patch(
                        facecolor=median_color, alpha=0.15, label="Prediction interval"
                    ),
                    Patch(
                        facecolor=outside_color,
                        alpha=0.5,
                        label="Observed quantile out of CI",
                    ),
                ]
                ax.legend(handles=legend_handles, loc="upper right", fontsize=8)
        if not smoke_test:
            plt.tight_layout()
            plt.show()
        plt.close(fig)

    def predicted_vs_observed_survival(
        self,
        facet_width: int = 8,
        facet_height: int = 6,
        time_unit: str | None = None,
    ):
        """Plot the Kaplan-Meier curve of the data against the median of the predicted survival."""
        pred_df = self.model_diag.predicted_survival
        if pred_df is None:
            self.model_diag.compute_predicted_survival()
            pred_df = self.model_diag.predicted_survival
        assert pred_df is not None

        full_obs = self.model_diag.model.data.full_obs
        assert full_obs.survival_outputs is not None
        obs_df = full_obs.to_pandas()
        events_df = obs_df[
            obs_df["output_name"] == full_obs.survival_outputs.log_hazard
        ]
        km_times, km_survival = kaplan_meier(
            events_df["time"].to_numpy(dtype=float),
            events_df["value"].to_numpy(dtype=bool),
        )

        xlabel, time_scale = time_scale_and_label(time_unit)
        times = pred_df["time"].to_numpy(dtype=float) / time_scale

        fig, ax = plt.subplots(figsize=(facet_width, facet_height))
        ax.set_facecolor("#fdfdfd")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.step(
            km_times / time_scale,
            km_survival,
            where="post",
            color="#033a0d",
            linewidth=1.5,
            label="Kaplan-Meier",
        )
        ax.plot(
            times,
            pred_df["median"],
            color="#D389C9",
            linewidth=1.5,
            linestyle="--",
            label="Predicted median",
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Survival probability")
        ax.set_ylim(0, 1.02)
        ax.legend(loc="upper right", fontsize=8)
        if not smoke_test:
            plt.tight_layout()
            plt.show()
        plt.close(fig)

    def conditional_codistributions(
        self,
        figsize: list[float] = [10, 10],
        contour_masses: list[float] = [0.5, 0.9, 0.99],
    ) -> None:
        """
        Produces a n x n grid of plots with:
           * on the diagonal: histograms of MAP and conditional samples (COND) +
              theoretical marginal under the SAEM-optimized
              population model N(0, Omega) (POP)
           * under the diagonal: pairwise scatter plots of the random effects
             eta (both COND and MAP) + contour plots of the population model density
           * above the diagonal: pairwise Pearson correlation coefficients
             for the eta. Empirical for COND and MAP, theoretical for POP

        Args:
            figsize : a two-item list with the figure x- and y- dimensions (in inches because why bother with metric)
            contour_masses: a list of floats corresponding to the population model percentiles to be represented as
            contours in the lower diagonal plots.

        """
        if not hasattr(self.model_diag.sampler, "map"):
            raise Exception("Call sample_conditional_distribution() first")
        sampler, model = self.model_diag.sampler, self.model_diag.model
        param_names, n = model.random_effect_names, len(model.random_effect_names)
        # Setting up the colors for the population model, conditional samples and MAP
        pop_cmap = plt.cm.Greys
        colors = {
            "POP": pop_cmap(0.9),
            "COND": plt.cm.Blues(0.7),
            "MAP": plt.cm.Oranges(0.6),
        }
        # the etas (random effects) sampled from the conditional distributions (COND)
        cond = sampler.total_samples.eta_samples.reshape(-1, n).detach().cpu().numpy()
        # the etas corresponding to the observed-data likelihood maximum a posteriori (MAP)
        maps = sampler.map.eta_samples.reshape(-1, n).detach().cpu().numpy()
        # the optimized covariance matrix of the etas. Needed to compute the correlations
        # in the populational model (POP) and to draw the pairwise density contours
        omega = model.omega_pop.detach().cpu().numpy()
        stds = np.sqrt(np.diag(omega))
        # the grid min (resp. max) is the min (resp. max) of all three COND, MAP and POP
        grids = [
            np.linspace(
                min(cond[:, k].min(), maps[:, k].min(), -4 * stds[k]),
                max(cond[:, k].max(), maps[:, k].max(), 4 * stds[k]),
                200,
            )
            for k in range(n)
        ]
        correlations = [
            ("POP", omega / np.outer(stds, stds)),
            ("COND", np.corrcoef(cond, rowvar=False)),
            ("MAP", np.corrcoef(maps, rowvar=False)),
        ]
        # Squared Mahalanobis radii of the ellipses enclosing the given masses of a 2D gaussian
        radii = stats.chi2.ppf(sorted(contour_masses), df=2)

        masses_str = "/".join(f"{m:.0%}" for m in contour_masses)
        pop_label = "Population model ~ N(0, Ω)" + (f" ({masses_str})" if n > 1 else "")

        fig, axes = plt.subplots(
            n, n, squeeze=False, figsize=figsize, sharex="col", layout="constrained"
        )
        # Row i -> eta on the y axis, column j -> eta on the x axis. Yes, that's counter-intuitive.
        for i, j in np.ndindex(n, n):
            ax = axes[i, j]
            if i < j:
                # Above the diagonal: correlation coefficients of POP, COND and MAP
                ax.axis("off")
                ax.text(
                    0.25,
                    0.8,
                    f"r(η_{param_names[i]}, η_{param_names[j]})",
                    fontsize=8,
                    transform=ax.transAxes,
                )
                for k, (source, corr) in enumerate(correlations):
                    ax.text(
                        0.25,
                        0.62 - 0.16 * k,
                        f"{corr[i, j]:.2f} ({source}) ",
                        color=colors[source],
                        fontsize=10,
                        fontweight="bold",
                        transform=ax.transAxes,
                    )
                continue
            if i == j:
                # Marginals: histograms of the samples and density of the population model
                ax.hist(
                    [cond[:, i], maps[:, i]],
                    density=True,
                    label=["Conditional samples", "MAP"],
                    color=[colors["COND"], colors["MAP"]],
                    zorder=1,
                )
                density = stats.norm.pdf(grids[i], scale=stds[i])
                ax.plot(
                    grids[i],
                    density,
                    color=colors["POP"],
                    linewidth=2.5,
                    zorder=0,
                )
                ax.set_title(f"η_{param_names[i]}")
                ax.set_yticks([])
            else:
                # Share the y axis only between scatter plots: the diagonal holds densities
                if j > 0:
                    ax.sharey(axes[i, 0])
                    ax.tick_params(axis="y", labelleft=False)
                else:
                    ax.set_ylabel(f"η_{param_names[i]}")
                ax.scatter(
                    cond[:, j],
                    cond[:, i],
                    color=colors["COND"],
                    alpha=0.4,
                    s=2,
                    zorder=1,
                )
                ax.scatter(maps[:, j], maps[:, i], color=colors["MAP"], s=5, zorder=2)
                xx, yy = np.meshgrid(grids[j], grids[i])
                points = np.stack([xx, yy], axis=-1)
                precision = np.linalg.inv(omega[np.ix_([j, i], [j, i])])
                mahalanobis = np.einsum("...k,kl,...l->...", points, precision, points)
                # Fill the ellipses, darker towards the center, below the samples. The bands
                # go outwards: [0, r_50%], [r_50%, r_90%]...
                ax.contourf(
                    xx,
                    yy,
                    mahalanobis,
                    levels=np.append(0, radii),
                    colors=pop_cmap(np.linspace(0.5, 0.1, len(radii))),
                    zorder=0,
                )
                ax.contour(
                    xx,
                    yy,
                    mahalanobis,
                    levels=radii,
                    colors=colors["POP"],
                    linewidths=1.4,
                    zorder=0,
                )
            if i == n - 1:
                ax.set_xlabel(f"η_{param_names[j]}")

        handles, labels = axes[0, 0].get_legend_handles_labels()
        handles = [Patch(facecolor=colors["POP"], edgecolor=None)] + handles
        labels = [pop_label] + labels
        fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)

        if not smoke_test:
            plt.show()
        plt.close(fig)

    def log_likelihood_around_estimates(
        self,
        nb_columns: int = 5,
        facet_width: float = 3.5,
        facet_height: float = 2.8,
    ) -> None:
        if self.model_diag.log_likelihood_around_estimates is None:
            self.model_diag.compute_log_likelihood_around_estimates()
        if self.model_diag.normalized_scores is None:
            self.model_diag.compute_normalized_scores()
        log_likelihood_variations = self.model_diag.log_likelihood_around_estimates
        normalized_scores = self.model_diag.normalized_scores

        names = list(dict.fromkeys(log_likelihood_variations["parameter"]))
        nb_rows = int(np.ceil(len(names) / nb_columns))
        fig, axes = plt.subplots(
            nb_rows,
            nb_columns,
            figsize=(facet_width * nb_columns, facet_height * nb_rows),
            squeeze=False,
        )
        grey = dict(color="grey", alpha=0.35, linewidth=0)
        for ax, name in zip(axes.flat, names):
            data = log_likelihood_variations[
                log_likelihood_variations["parameter"] == name
            ]
            estimate = data["estimate"].iloc[0]
            reference = data["log_likelihood_at_estimates"].iloc[0]
            ax.plot(
                data["value"],
                data["complete_log_likelihood"] - reference,
                "o-",
            )
            ax.axvline(estimate, color="red", linewidth=1.2, label="SAEM estimate")
            y_limits = ax.get_ylim()
            slope = normalized_scores.loc[name, "total_score"]
            ax.plot(
                data["value"],
                slope * (data["value"] - estimate),
                "--",
                color="orange",
                label="Tangent from the score (slope = score)",
            )
            ax.set_ylim(y_limits)
            ax.margins(x=0.15)
            left, right = ax.get_xlim()
            lowest_valid = max(left, data["lowest_valid_value"].iloc[0])
            highest_valid = min(right, data["highest_valid_value"].iloc[0])
            ax.axvspan(left, lowest_valid, label="Outside the valid domain", **grey)
            ax.axvspan(highest_valid, right, **grey)
            ax.set_xlim(left, right)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_title(name)
            ax.grid(True, linestyle="--", alpha=0.3)
        for ax in list(axes.flat)[len(names) :]:
            ax.axis("off")
        axes[0, 0].set_ylabel("Δ complete-data log-likelihood")
        fig.suptitle("Complete-data log-likelihood around the estimates")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
        legend_height = 0.45 / fig.get_figheight()

        if not smoke_test:
            plt.tight_layout(rect=(0, legend_height, 1, 1))
            plt.show()
        plt.close(fig)

    def fisher_information_diagnostics(
        self,
        row_height: float = 0.27,
        figure_width: float = 7,
    ) -> None:
        if self.model_diag.normalized_scores is None:
            self.model_diag.compute_normalized_scores()
        error_message = None
        if self.model_diag.standard_errors is None:
            try:
                self.model_diag.compute_fisher_information_matrix()
            except ValueError as error:
                error_message = str(error)
        normalized_scores = self.model_diag.normalized_scores
        information = self.model_diag.fisher_information_matrix
        standard_errors = self.model_diag.standard_errors

        names = list(normalized_scores.index)
        positions = np.arange(len(names))
        figure_height = max(2.5, 1.4 + row_height * len(names))

        def show(fig):
            if not smoke_test:
                plt.tight_layout()
                plt.show()
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(figure_width, figure_height))
        ax.axvspan(-1.96, 1.96, color="grey", alpha=0.2, linewidth=0)
        ax.barh(positions, normalized_scores["z_score"], height=0.6)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_yticks(positions, names)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlabel(
            "Score divided by the standard deviation of its sampling error\n(grey: ±1.96, expected at the maximum likelihood)"
        )
        ax.set_title("Normalized score")
        ax.grid(True, axis="x", linestyle="--", alpha=0.3)
        show(fig)

        if information is not None:
            scales = np.sqrt(np.abs(np.diag(information.values)))
            scales[scales == 0] = 1.0
            scaled_information = information.values / np.outer(scales, scales)
            nb_negative = int((np.linalg.eigvalsh(scaled_information) <= 0).sum())
            fig, ax = plt.subplots(figsize=(figure_width + 1.5, figure_height + 2))
            image = ax.imshow(
                scaled_information, cmap="bwr", vmin=-1, vmax=1, aspect="auto"
            )
            ax.set_xticks(positions, names, rotation=70, ha="right")
            ax.set_yticks(positions, names)
            fig.colorbar(image, ax=ax, shrink=0.7)
            ax.set_title(
                "Normalized Fisher information matrix\n"
                f"{nb_negative} direction(s) of negative curvature out of {len(names)}"
            )
            show(fig)

        if error_message is not None:
            print(
                "Standard errors and distance to the maximum likelihood are not available.\n"
                + textwrap.fill(error_message, 100)
            )
            return

        se = standard_errors["se"].to_numpy()
        fig, ax = plt.subplots(figsize=(figure_width, figure_height))
        ax.barh(positions, se, height=0.6)
        for position, value in zip(positions, se):
            if np.isfinite(value):
                ax.text(value, position, f" {value:.3g}", va="center", fontsize=8)
        if np.isfinite(se).any():
            ax.set_xlim(0, 1.2 * se[np.isfinite(se)].max())
        ax.set_yticks(positions, names)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlabel("Standard error, on the internal scale")
        ax.set_title("Standard errors")
        ax.grid(True, axis="x", linestyle="--", alpha=0.3)
        show(fig)

        fig, ax = plt.subplots(figsize=(figure_width, figure_height))
        ax.errorbar(
            standard_errors["distance_to_maximum"],
            positions,
            xerr=1.96 * standard_errors["distance_to_maximum_sd"],
            fmt="o",
            linewidth=2,
        )
        for bound in (-1, 1):
            ax.axvline(bound, color="grey", linestyle="--", linewidth=0.8)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_yticks(positions, names)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xlabel(
            "Distance, in standard errors of the estimate\n(bar: 95 % uncertainty, narrower with more conditional samples)"
        )
        ax.set_title("Distance to the maximum likelihood")
        ax.grid(True, axis="x", linestyle="--", alpha=0.3)
        show(fig)


def kaplan_meier(
    durations: np.ndarray, event_observed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Kaplan-Meier estimate of the survival curve."""
    event_times = np.unique(durations[event_observed])
    at_risk = (durations[None, :] >= event_times[:, None]).sum(axis=1)
    nb_events = (
        (durations[None, :] == event_times[:, None]) & event_observed[None, :]
    ).sum(axis=1)
    survival = np.cumprod(1 - nb_events / at_risk)
    times = np.concatenate([[0.0], event_times, [durations.max()]])
    survival = np.concatenate(
        [[1.0], survival, survival[-1:] if len(survival) else [1.0]]
    )
    return times, survival
