# SAEM implementation

This note is not intended to be a complete introduction to SAEM nor a mathematical proof of its convergence. The interested reader might refer to [^Delyon99], [^Tanner93], [^Dempster77], [^Lindstrom90].

## Pre-requisites

In order to run SAEM, the following elements are necessary

- an NLME model (implemented as described in the [dedicated note](./nlme_model.md))
- a data set, containing observations for each patient of the NLME model
- initial values, or guesses, of the distribution parameters of the NLME model. They only start the optimizer: they are not Bayesian priors.

> [!TIP] Implementation:
> The `PySaem` class implements the optimizer that allows to run SAEM. The source code is available in [optimizer.py](../vpop_calibration/saem/optimizer.py)

## SAEM overview

SAEM is an iterative algorithm and its implementation here is seperated into three phases: **burn-in**, **learning** and **smoothing**, each phase itself being composed of several iterations.

Each SAEM iteration $k$ is split into the following two steps:

- **E-step**: new random effects are sampled by performing transitions of a Markov Chain Monte-Carlo (MCMC) kernel
- **M-step**: the sufficient statistics are updated, as well as the residual error variance, with **stochastic approximation** using step size $\gamma_k$.

The three phases differ in how these two steps are orchestrated:
  * **burn-in**: runs only MCMC transitions while keeping population parameters fixed (M-step is skipped)
  * **learning**: updates both individual Gaussian parameters and population parameters (both E-step and M-step are run). The stochastic approximation estimates (see sub-section "1.2 Stochastic approximation") are updated with $\gamma_k = 1$, meaning there is **no averaging** with their previous values.
  * **smoothing**: updates the population parameters using decaying step sizes to stabilize the stochastic approximation estimates. $\gamma_{k} = k^{-r}$ where $k$ here denotes the iteration number of the smoothing phase and $r$ is referred to as `learning_rate_power` in the SAEM config. Note that a necessary condition for convergence is that $\sum_k \gamma_{k} = \infty$ and $\sum_k \gamma_{k}^2 \lt \infty$ which means $\frac{1}{2} \lt r \leq 1$.


### SAEM iterations

Some notation reminders (see [nlme_model.md](./nlme_model.md)):

```math
\begin{align*}
n&\text{: number of patients,}
\end{align*}
```

For patient $i$, the random-effect parameters $\phi_i$ are assumed to take the following form:

```math
\log \phi_i = X_i \beta + \eta_i \tag{1}
```
```math
\eta_i \sim \mathcal{N}(0, \Omega)
```

SAEM keeps track of the following throughout its iterations, here $k$ denotes the iteration index:

```math
\begin{align*}
\beta_k&\text{: current estimate of population effects,} \\
\eta^{(k)}&\text{: current individual random effects,} \\
\Omega_k&\text{: current random effects covariance matrix,} \\
\phi^{(k)} & \text{: current random-effect parameter estimates,} \\
\psi_k&\text{: current fixed effects,} \\
\sigma_k^2&\text{: current estimate of the variance of the measurement error noise, later referred to as residual variance} \\
s_{i,k}^{\text{mean}}&\text{: current stochastic approximation of the expectation of } \log \phi_i \text{ (one per patient),} \\
s_k^{\text{second}}&\text{: current stochastic approximation of the expectation of the second-moment sufficient statistic,} \\
\gamma_k & \text{: current stochastic approximation step size}
\end{align*}
```

### 1. E-step

SAEM is a stochastic-approximation version of standard EM. It replaces the usual E-step with two steps:

#### 1.1 Simulation step

The simulation step consists of drawing new random effects from their current conditional distribution:
```math
\eta^{(k+1)} \sim p(\cdot | \mathbf{y} ; \beta_k, \Omega_k, \psi_k, \sigma_k^2)
```
Because direct sampling is generally intractable, the implementation approximates it using an MCMC procedure that applies Metropolis-Hastings transitions, starting from $\eta^{(k)}$ and targeting this conditional distribution (see the `mh_step()` function in [metropolis_hastings.py](../vpop_calibration/metropolis_hastings.py)).

The random-effect parameters $\phi^{(k+1)}$ corresponding to the sampled random effects are computed via (1) using $\beta_k$.

#### 1.2 Stochastic approximation

#### 1.2.1 Sufficient statistics

The stochastic approximation is applied to the per-patient mean and to the second-moment sufficient statistics:

```math
\begin{align*}
s_{i,k+1}^{\text{mean}} &= \gamma_k \log \phi_i^{(k+1)} + (1-\gamma_k)s_{i,k}^{\text{mean}}\\
\tilde S_{k+1}^{\text{second}} &= \sum_i \log \phi_i^{(k+1)} \left(\log \phi_i^{(k+1)}\right)^T\\
s_{k+1}^{\text{second}} &= \gamma_k \tilde S_{k+1}^{\text{second}} + (1-\gamma_k)s_{k}^{\text{second}}
\end{align*}
```

The mean statistic is kept per patient because the design matrix $X_i$ differs between patients.

The expressions above assume a single MCMC chain for the sake of clarity. When multiple chains are involved (see the `nb_chains` option), they are further averaged over all chains.  

#### 1.2.2 Residual variance

For the sake of simplicity, we assume an additive error noise model in the following.

Contrary to textbook SAEM where the variance update is part of the M-step, this implementation applies stochastic approximation directly to its maximum-likelihood estimate:

```math
\hat \sigma_{k+1}^2 = \frac{1}{N_{obs}} \sum_i \sum_j \left[y_{i,j} - f(\theta^{(k+1)}_i, t_{i,j})\right]^2
```
During the learning phase, the implementation applies a deterministic decay limiter to prevent the residual variance from decreasing too quickly. For each component of the variance, the target is first replaced by

```math
\tilde \sigma_{k+1}^{2} = \max\left(\hat \sigma_{k+1}^2,\alpha \sigma_{k}^2\right).
```
where $\alpha$ is the `annealing_factor` attribute of `SaemConfigDict`.
The stochastic-approximation update is then

```math
\sigma_{k+1}^{2}
=
\gamma_k\tilde \sigma_{k+1}^{2}
+
(1-\gamma_k)\sigma_{k}^{2}.
```

### 2 M-step

#### 2.1 Population effects $\beta$

The population effects are the generalized least squares estimate weighted by the current covariance matrix $\Omega_k$, so that covariate coefficients account for the correlations between parameters:

```math
\left(\sum_i {X_i}^T \Omega_k^{-1} X_i\right)\beta_{k+1} = \sum_i {X_i}^T \Omega_k^{-1} s_{i,k+1}^{\text{mean}} \tag{2}
```

Since $\beta$ and $\Omega$ depend on each other, $\beta_{k+1}$ is computed with $\Omega_k$ instead of maximizing over both jointly (a single ECM step [^Meng93]).

#### 2.2 Covariance matrix $\Omega$


With $\mu_i = X_i \beta_{k+1}$, the target covariance matrix $\Omega$ reads

```math
\hat \Omega_{k+1} = \frac{1}{n} \left( s_{k+1}^{\text{second}} - \sum_i \left( \mu_i \left(s_{i,k+1}^{\text{mean}}\right)^T + s_{i,k+1}^{\text{mean}} \mu_i^T - \mu_i \mu_i^T \right) \right)
```

which is the expectation of $\frac{1}{n}\sum_i (\log \phi_i - \mu_i)(\log \phi_i - \mu_i)^T$ expressed with the sufficient statistics.

Let $\tilde\Omega_{k+1}$ denote the covariance obtained after clamping the eigenvalues of $\hat\Omega_{k+1}$ to $10^{-6}$. During the learning phase, its target diagonal variances are replaced by

```math
d_{k+1,j}
=
\max\left((\tilde\Omega_{k+1})_{jj},
\alpha(\Omega_k)_{jj}\right)
```
to prevent the marginal variances from decreasing too quickly.
The final covariance matrix is reconstructed from these adjusted variances and the correlation matrix of $\tilde\Omega_{k+1}$:

```math
\Omega_{k+1}
=
\mathrm{diag}\left(\sqrt{d_{k+1,j}}\right)\operatorname{Corr}(\tilde\Omega_{k+1})\mathrm{diag}\left(\sqrt{d_{k+1,j}}\right)
```
During the smoothing phase, this decay limiter is disabled and
```math
\Omega_{k+1}=\tilde\Omega_{k+1}
```


#### 2.3 Model intrinsic and survival coefficients $\psi$ update

The model intrinsic (MI) parameters are non-variable parameters: individual parameters whose variability is fixed to zero, so that all patients share the same value. Their target is computed by maximizing the complete-data log-likelihood, all the random effects remaining fixed.

```math
\hat \psi^{k+1} = \underset{\psi}{\arg \max} \,\ell_c (\Theta; \mathbf y, \eta)
```

Only the observation term of the complete-data log-likelihood depends on $\psi$ so we can directly minimize the mean over 
patients of the negative observation log-likelihood, evaluated on one MCMC branch $J_k$ drawn uniformly at each SAEM iteration:
```math
h(\psi) = -\frac{1}{N}\sum_i \log p(y_i \mid \phi_{J_k,i}^{(k+1)}, \psi; \sigma_k^2)
```

Because maximizing the above is computationally intensive, the implementation combines partial minimization and stochastic approximation: 
$\hat \psi^{k+1}$ is obtained after running only `fixed_effects_nb_iter` iterations (default number is 1) of the Adam minimizer [^Adam14] using a finite-difference estimate of the gradient of $h(\psi)$.  
Then, we use stochastic approximation for the update:
```math
\psi^{k+1} = \gamma_k\hat \psi_{k+1} +  (1-\gamma_k)\psi_{k}
```

### References

[^Tanner93]: Tanner, M. A. (1993). Tools for statistical inference (Vol. 3). New York: Springer. https://doi.org/10.1007/978-1-4684-0192-9

[^Dempster77]: Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. Journal of the royal statistical society: series B (methodological), 39(1), 1-22. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x

[^Delyon99]: Bernard Delyon. Marc Lavielle. Eric Moulines. "Convergence of a stochastic approximation version of the EM algorithm." Ann. Statist. 27 (1) 94 - 128, February 1999. https://doi.org/10.1214/aos/1018031103

[^Lindstrom90]: Lindstrom, M. J., & Bates, D. M. (1990). Nonlinear mixed effects models for repeated measures data. Biometrics, 673-687. https://doi.org/10.2307/2532087

[^KuhnLavielle05]: E. Kuhn, M. Lavielle (2005). Maximum likelihood estimation in nonlinear mixed effects models. Computational Statistics & Data Analysis, Volume 49, Issue 4. https://doi.org/10.1016/j.csda.2004.07.002.

[^Meng93]: Meng, X. L., & Rubin, D. B. (1993). Maximum likelihood estimation via the ECM algorithm: A general framework. Biometrika, 80(2), 267-278. https://doi.org/10.1093/biomet/80.2.267

[^Adam14]: Diederik P. Kingma, Jimmy Ba (2014). Adam: A Method for Stochastic Optimization. https://arxiv.org/abs/1412.6980
