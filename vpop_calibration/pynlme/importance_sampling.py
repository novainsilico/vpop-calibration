import torch
import torch.distributions as dist
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from typing import Any

from vpop_calibration.pynlme.model import StatisticalModel
from vpop_calibration.pynlme.conditional_distribution import ConditionalDistribSamples
from vpop_calibration.config import smoke_test, device, default_dtype
from vpop_calibration.compatibility import tqdm


class ImportanceSampler:
    def __init__(self, model: StatisticalModel, df: float = 5.0):
        self.model = model
        self.dist: dist.StudentT | None = None
        self.df = df

    def get_state_dict(self) -> dict[str, Any]:
        if self.dist is None:
            loc = None
            scale = None
        else:
            loc = self.dist.loc.detach().cpu().numpy().tolist()
            scale = self.dist.scale.detach().cpu().numpy().tolist()
        if hasattr(self, "log_lik"):
            ll = self.log_lik
        else:
            ll = None
        state = {"df": self.df, "loc": loc, "scale": scale, "log_lik": ll}
        return state

    @classmethod
    def from_state_dict(
        cls, model: StatisticalModel, state_dict: dict[str, Any]
    ) -> "ImportanceSampler":
        instance = cls(model=model, df=state_dict["df"])
        if state_dict["loc"]:
            instance.dist = dist.StudentT(
                df=torch.tensor(instance.df, device=device),
                loc=torch.as_tensor(
                    state_dict["loc"], device=device, dtype=default_dtype
                ),
                scale=torch.as_tensor(
                    state_dict["scale"], device=device, dtype=default_dtype
                ),
            )
        if state_dict["log_lik"]:
            instance.log_lik = state_dict["log_lik"]

        return instance

    def fit_student_t_proposal(
        self, conditional_samples: ConditionalDistribSamples
    ) -> None:
        etas = conditional_samples.eta_samples

        nb_samples, nb_patients, nb_random_effects = etas.shape
        assert (
            nb_samples > 1
        ), "Need more than one sample to estimate the student distribution."

        mu = torch.mean(etas, dim=0)
        clamped_variances = torch.clamp(torch.var(etas, 0), 1e-6)
        standard_deviations = torch.sqrt(clamped_variances)

        self.dist = dist.StudentT(
            df=torch.tensor(self.df, device=device), loc=mu, scale=standard_deviations
        )

    def _student_t_log_prob(self, student_samples: torch.Tensor) -> torch.Tensor:
        # Computes the log-density of a multivariate Student's t-distribution:
        assert (
            self.dist is not None
        ), "Invalid call of `_student_t_log_prob` before `fit_student_t_proposal`"
        log_prob = self.dist.log_prob(student_samples)
        return log_prob.sum(dim=-1)

    def _generate_student_samples(self, nb_samples: int) -> torch.Tensor:
        assert (
            self.dist is not None
        ), "Invalid call of `_generate_student_samples` before `fit_student_t_proposal`"

        samples = self.dist.rsample((nb_samples,))
        return samples

    def compute_likelihood(self, nb_samples: int = 100, chunk_size: int = 20) -> None:

        if smoke_test:
            nb_samples = 2

        student_samples = self._generate_student_samples(nb_samples=nb_samples)

        log_q = self._student_t_log_prob(student_samples=student_samples)

        chunks = torch.split(student_samples, chunk_size, dim=0)
        log_posterior_chunks = []
        with tqdm(
            total=nb_samples,
            desc="Importance sampling",
            disable=not self.model.config.progress_bar,
        ) as pbar:
            for samples_chunk in chunks:
                predictions = self.model.log_posterior_etas_all_patients(samples_chunk)
                log_posterior_chunks.append(predictions.log_posterior)
                pbar.update(samples_chunk.shape[0])
        log_posterior = torch.cat(log_posterior_chunks, dim=0)

        N_tensor = torch.tensor(nb_samples, device=device, dtype=default_dtype)

        log_weights = log_posterior - log_q
        marginal_log_lik = torch.logsumexp(log_weights, dim=0) - torch.log(N_tensor)
        log_lik = marginal_log_lik.sum()
        self.log_lik = log_lik.item()
        self.nb_proposal_samples = nb_samples

        self.effective_sample_sizes = torch.exp(
            2 * torch.logsumexp(log_weights, dim=0)
            - torch.logsumexp(2 * log_weights, dim=0)
        )

    def plot_effective_sample_sizes(self) -> None:
        assert hasattr(
            self, "effective_sample_sizes"
        ), "Invalid call of `plot_effective_sample_sizes` before `compute_likelihood`"
        effective_sample_sizes = np.sort(
            self.effective_sample_sizes.detach().cpu().numpy()
        )
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(
            np.arange(1, len(effective_sample_sizes) + 1), effective_sample_sizes, "o"
        )
        ax.axhline(
            self.nb_proposal_samples,
            color="black",
            linewidth=1.5,
            label=f"Target: number of proposal samples ({self.nb_proposal_samples})",
        )
        ax.set_yscale("log")
        ax.set_ylim(0.8, 2 * self.nb_proposal_samples)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel(
            "Patients, sorted by effective sample size\n\n"
            "The effective sample size of a patient is the number of proposal\n"
            "samples that really count in its likelihood estimate: all of them\n"
            "when their weights are equal, 1 when a single sample carries almost\n"
            "all the weight."
        )
        ax.set_ylabel("Effective sample size")
        ax.set_title("Importance sampling: effective sample size of each patient")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="lower right")
        if not smoke_test:
            plt.tight_layout()
            plt.show()
        plt.close(fig)
