# Non-linear mixed effect models implementation

This note is not intended to provide an exhaustive introduction to non-linear mixed effects (NLME) modeling. The goal is to introduce some notation and link it with the implemented code to support the user's understanding of the algorithms. The interested reader could refer to [^Lindstrom90] for a complete introduction.

## Statistical model

Consider a data set $\bf{y}$ of longitudinal observations for $N$ individuals. For each individual $i$, $y_{i,j}, j=1\dots m_i$ observations have been collected at times $t_j$. An NLME model associates a structural model $f$ and an error model $g$ to predict the observations as follows

```math
y_{i,j} = f(\theta_i,t_{i,j}) + g(\theta_i, t_{i,j}, \sigma) \varepsilon_{i,j}, \\
\varepsilon_{i,j} \sim  \mathcal{N}(0,1)
```

The observations $y_{i,j}$ may be vector-valued, in the case where multiple outcomes are measured.

The structural model is the simulation model, either a QSP model or a surrogate model in our context, see [Structural model](#structural-model).

The structural model inputs are population parameters which follow a certain distribution - see [Patient descriptors](#patient-descriptors).

### Structural model

The structural model $f$ represents the simulation model. It deterministically maps patient descriptors and observation time to model outcomes.

For the moment, four instances can be used:

1. `StructuralAnalytical`: an analytical model
2. `StructuralGp`: a Gaussian process surrogate
3. `StructuralSbml`: an SBML model, will be solved using the roadrunner[^roadrunner] library
4. `StructuralJinko`: a Jinko model (loaded from a CM.json file), will use a Jinko (formerly simwork) executable for solving

### Patient descriptors

The patient descriptors $\theta_i$ are divided in 4 groups:

- Covariates, denoted as $\nu_i$. These are informed by the data set, which gives their value for each patient. The structural model uses them directly as inputs (`covariates` in the input parameters).
- Random-effect parameters, denoted as $\phi_i$. These are parameters with inter-individual variability. Their distribution is unknown (to be calibrated).
- Covariate effects: a covariate of the data set may also influence a random-effect parameter. Its effect is incorporated inside the statistical model (`covariate_effects` of a random-effect parameter), and the structural model does not need to use it.
- MI: Model intrinsic, denoted as $\psi_i$. These are parameters which are assumed to be constant in the population, but their value is unknown (to be calibrated).

#### Random-effect parameters

The random-effect parameters are assumed to follow a multivariate log-normal distribution

```math
\log \phi_i = X_i\beta + \eta_i, \\
\eta_i \sim \mathcal{N}(0, \Omega)
```

where $\beta$ is the vector of population parameters, containing the means and the covariate coefficients, and $X_i$ is the design matrix of individual $i$, containing the covariate values.

##### Covariate effects

Considering that $n_{RE}$ random-effect parameters are described, and for each random-effect parameter $k$, the covariates $c_{k,1}, \dots, c_{k,n_k}$ have an influence, the total number of $\beta$ values is $n_\beta = n_{RE} + \sum_{k=1}^{n_{RE}} n_k$. For each covariate $c_{k,j}$ which has an influence on random-effect parameter $k$, the associated covariation coefficient is denoted as $\rho_{c_{k,j} \rightarrow \mu_k}$ (coefficient of the influence of $c_{k,j}$ on $\mu_k$). The vector of fixed effects $\beta$ and the design matrices $X_i$ are thus formulated as:

```math
\beta = \begin{pmatrix}
\log(\mu_1) \\
\rho_{c_{1,1} \rightarrow\mu_1} \\
\dots \\
\rho_{c_{1,n_1} \rightarrow\mu_1} \\
\dots \\
\log(\mu_2) \\
\rho_{c_{1,2} \rightarrow \mu_2} \\
\dots
\end{pmatrix} \\
X_i = \begin{pmatrix}
1 & c_{1,1}^i & \dots & c_{1,n_{1}}^i & 0 & \dots \\
0 & 0 & 0 & 0 & 1 & c_{2,1} & \dots & c_{2,n_2} & 0 \\
\dots
\end{pmatrix}
```

> [!NOTE]
> It is generally a good idea to _center_ the covariates.
> The typical value $\mu_k$ is the value of a patient whose covariates are all zero.
> If no patient is close to zero (a body weight in kg, for example), $\mu_k$ and the coefficient $\rho$ of the covariate cannot be estimated separately.
> Raising one and lowering the other gives almost the same predictions.

> [!NOTE]
> For the moment, only exponential covariates are implemented in the NLME, which implies that only continuous values may be taken into account in the covariate values. Different models are possible, and will be considered in future releases.

##### Random effects

The inter-individual variability of random-effect parameters is described via the random effects vectors $\eta_i$, which follow a centered multivariate normal distribution with covariance matrix $\Omega$ (size $n_{RE} \times n_{RE}$).

> [!NOTE]
> For the moment, only log-normal multivariate distribution is implemented, but other transformations of the parameter space are possible. The log transformation is a natural choice for QSP models, as it ensures all parameter values (structural model inputs) $\theta_i$ remain positive.

#### Implementation

Parameter descriptors are defined when initiating an NLME model:

```python
input_params = {
    # Model intrinsic parameters: initial value in the physical scale
    "model_intrinsic": {"k_a": {"initial_value": 0.5}},
    # Random-effect parameters: initial value in the physical scale, and initial
    # variance (omega) of its log (or logit)
    "random_effect_parameters": {
        "k_21": {
            "initial_value": 1.1,
            "initial_omega": 0.25,
            # Covariate effect: one value of `foo` must appear for each patient in the data set
            "covariate_effects": {"foo": {"coef_name": "cov_foo_k21", "initial_value": 0.5}},
        },
        "k_12": {"initial_value": 0.45, "initial_omega": 0.25},
    },
    # Covariates used directly by the structural model
    "covariates": ["weight"],
    "error_model": {"conc": {"error_type": "additive", "initial_variance": 0.1}},
}
```

These are initial values for the optimizer, not Bayesian priors: the calibration maximizes the likelihood only.

### Error model

Different residual error models may be used to represent the unexplained variability.

#### Additive

If the selected model is additive, the NLME predictions are written as:

```math
y_{i,j} = f(\theta_i, t_{i,j}) + \sigma \varepsilon_{i,j}, \\
\mathbf{E}[y_{i,j} | \theta_i] = f(\theta_i, t_{i,j})\\
 Var[y_{i,j} | \theta_i] = \sigma^2,
```

#### Proportional

If the selected error model is proportional, the NLME predictions are written as

```math
y_{i,j} = f(\theta_i, t_{i,j}) (1 + \sigma \varepsilon_{i,j}), \\
\mathbf{E}[y_{i,j}|\theta_i] = f(\theta_i, t_{i,j}) \\
 Var[y_{i,j} | \theta_i] = (\sigma f(\theta_i, t_{i,j}))^2
```

> [!NOTE]
> For the moment, only `additive` and `proportional` error models are implemented. Future releases will add different options.

## Likelihood maximization

We now define the different likelihoods associated with the NLME paradigm. These definitions will be useful to understand the [SAEM-specific documentation](./saem_implementation.md).

For the sake of simplicity, we assume in the following that all parameters are random-effect parameters ($\theta_i = \phi_i$).

### Observed- and complete-data likelihoods

The objective is to maximize the observed data likelihood, with respect to the (NLME) model parameters. The full list of parameters is hereby denoted as $\Theta$ and contains:

- $\beta$ (list of population parameters),
- $\Omega$ (covariance matrix of individual random effects),
- $\sigma^2$ (residual variance), one per model output.


Under the assumption that patients observations are independent, the **observed-data** log-likelihood reads:
```math

\ell(\Theta;\mathbf y)
=\sum_i\log\int_{\eta_i}
p(\mathbf y_i\mid\eta_i;\beta, \sigma^2)
p(\eta_i\mid\Omega)\,d\eta_i.
```
Because this integral is difficult to compute, the SAEM algorithm instead uses the **complete-data** log-likelihood:

```math
\ell_c (\Theta; \mathbf y, \eta)
=\sum_i\left[
\log p(\mathbf y_i\mid\eta_i;\beta, \sigma^2)
+\log p(\eta_i\mid\Omega)
\right].
```

Under suitable conditions, iteratively maximizing the conditional expectation of $\ell_c$ (by a succession of E- and M- steps) converges towards a stationary point of the observed-data likelihood.

The two contributions to the complete-data log-likelihood are detailed below.

### Likelihood of observations

The first contribution is the sum over all patients of the log-likelihood of the individual observations $\mathbf y_i$ given the individual parameters $\eta_i$.
For a given patient $i$, the log-likelihood reads:

```math
\log p(\mathbf y_i | \eta_i; \beta, \sigma^2) = -\frac{1}{2} \sum_{j=1}^{m_i} \Big(  \log (2\pi g(\eta_i,\beta, t_{i,j}, \sigma^2)^2) + \frac{(f(\eta_i, \beta, t_{i,j}) - y_{i,j})^2}{g(\eta_i, \beta, t_{i,j}, \sigma^2)^2} \Big)
```
and quantifies how plausible this patient's observations are given the population parameters and this patient's random effects.

> [!TIP]
> see [log_likelihood_observation()](../vpop_calibration/pynlme/residuals.py)

Under an additive noise assumption (the simplest case; a combined additive and proportional model is also common with biological data), this is
```math
\log p(\mathbf y_i | \eta_i; \beta, \sigma^2) = -\frac{1}{2} \sum_{j=1}^{m_i} \Big(  \log (2\pi \sigma^2) + \frac{(f(\eta_i, \beta, t_{i,j}) - y_{i,j})^2}{\sigma^2} \Big)
```
which is just the usual residual-sum-of-squares term scaled by $\sigma^2$ plus a penalty term on $\sigma^2$.

### Random-effects prior density

The second contribution is

```math
\log p(\eta_i | \Omega) = -\frac{1}{2} (n_{RE}  \log(2 \pi) + \log|\Omega| + \eta_i^T \Omega^{-1} \eta_i)
```
and quantifies how plausible the individual deviations $\eta_i$ are under the current population distribution.

> [!TIP]
> This is implemented in the `StatisticalModel` class, as the method `log_prior_etas()` - see [model.py](../vpop_calibration/pynlme/model.py)

[^Lindstrom90]: Lindstrom, M. J., & Bates, D. M. (1990). Nonlinear Mixed Effects Models for Repeated Measures Data. Biometrics, 46(3), 673–687. https://doi.org/10.2307/2532087

[^roadrunner]: https://pypi.org/project/roadrunner/
