import math
import torch
import torch.distributions as dist
from typing import Any

from vpop_calibration.pynlme.model import StatisticalModel
from vpop_calibration.pynlme.conditional_distribution import ConditionalDistribSamples
from vpop_calibration.config import smoke_test, device, default_dtype
from vpop_calibration.compatibility import tqdm


class MultivariateStudentT:
    def __init__(self, df: float, loc: torch.Tensor, scale: torch.Tensor):
        self.df = df
        self.loc = loc
        self.scale = scale
        self.scale_tril = torch.linalg.cholesky(scale)

    def rsample(self, sample_shape: tuple[int, ...]) -> torch.Tensor:
        normal = torch.randn(
            *sample_shape, *self.loc.shape, device=device, dtype=default_dtype
        )
        chi2 = dist.Chi2(torch.tensor(self.df, device=device, dtype=default_dtype))
        mixing = chi2.sample((*sample_shape, *self.loc.shape[:-1], 1))
        correlated = (self.scale_tril @ normal.unsqueeze(-1)).squeeze(-1)
        return self.loc + correlated * torch.sqrt(self.df / mixing)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        dimension = self.loc.shape[-1]
        standardized = torch.linalg.solve_triangular(
            self.scale_tril, (value - self.loc).unsqueeze(-1), upper=False
        ).squeeze(-1)
        log_determinant = torch.log(
            torch.diagonal(self.scale_tril, dim1=-2, dim2=-1)
        ).sum(dim=-1)
        squared_distance = (standardized**2).sum(dim=-1)
        return (
            math.lgamma((self.df + dimension) / 2)
            - math.lgamma(self.df / 2)
            - dimension / 2 * math.log(self.df * math.pi)
            - log_determinant
            - (self.df + dimension) / 2 * torch.log1p(squared_distance / self.df)
        )


class ImportanceSampler:
    def __init__(self, model: StatisticalModel, df: float = 5.0):
        self.model = model
        self.dist: MultivariateStudentT | None = None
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
            loc = torch.as_tensor(state_dict["loc"], device=device, dtype=default_dtype)
            scale = torch.as_tensor(
                state_dict["scale"], device=device, dtype=default_dtype
            )
            if scale.dim() == loc.dim():
                scale = torch.diag_embed(scale**2)
            instance.dist = MultivariateStudentT(df=instance.df, loc=loc, scale=scale)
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
        centered = etas - mu
        covariances = torch.einsum("spi,spj->pij", centered, centered) / (
            nb_samples - 1
        )
        jitter = 1e-6 * torch.eye(nb_random_effects, device=device, dtype=default_dtype)

        self.dist = MultivariateStudentT(df=self.df, loc=mu, scale=covariances + jitter)

    def _student_t_log_prob(self, student_samples: torch.Tensor) -> torch.Tensor:
        # Computes the log-density of a multivariate Student's t-distribution:
        assert (
            self.dist is not None
        ), "Invalid call of `_student_t_log_prob` before `fit_student_t_proposal`"
        return self.dist.log_prob(student_samples)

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

        marginal_log_lik = torch.logsumexp(log_posterior - log_q, dim=0) - torch.log(
            N_tensor
        )
        log_lik = marginal_log_lik.sum()
        self.log_lik = log_lik.item()
