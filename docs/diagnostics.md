# Diagnostics

These diagnostics assess the fit of the structural model, residual error model, and individual variability.

Notation follows the [NLME model documentation](./nlme_model.md): 

  * $y_{ij}$ is the observation for patient $i$ at time $t_{ij}$
  * $f_{ij}$ or $f(\theta_i, t_{ij})$ is the corresponding model prediction
  * $\theta_i$ are the model parameters for patient $i$
  * $g(\theta_i, t_{ij})^2$ is the residual variance (_e.g._ $\sigma^2$ for an additive model)
  * $\eta_i \sim \mathcal N(0,\Omega)$ are the random effects

All diagnostics use the fitted population parameters, held fixed.

| Diagnostic | Checks | Expected if the model or data are adequate |
|---|---|---|
| IWRES | structural + error model, per patient | $\approx\mathcal N(0,1)$ when shrinkage is low |
| PWRES | population predictions + variability | mean $\approx 0$, variance $\approx 1$ |
| NPDE | full predictive distribution | $\approx\mathcal N(0,1)$ | 
| VPC | quantiles over time | observed within simulated bands | 
| Log-likelihood | overall fit (model comparison) | only relative to other models | 
| Shrinkage | informativeness of individual data | lower values support interpretation of individual estimates | 
| MAP vs covariate | completeness of model fixed effects | absence of unmanaged correlations support model completeness |
| Log-likelihood around the estimates | SAEM convergence, parameter by parameter | each curve peaks at the SAEM estimate |
| Normalized score | SAEM convergence | within $\pm 1.96$ |
| Fisher information matrix | curvature of the likelihood at the estimates | positive definite |
| Standard errors | precision of the estimates | small compared with the estimates |
| Distance to the maximum likelihood | SAEM convergence, in standard errors | small compared with 1 |

## Individual Weighted Residuals (IWRES)

IWRES measure the discrepancy between observations and individual predictions, normalized by the residual standard deviation:

```math
\mathrm{IWRES}_{ij} = \frac{y_{ij}-f(\hat\theta_i,t_{ij})}{g(\hat\theta_i,t_{ij})}.
```

$\hat\theta_i$ is the approximate MAP: the highest-posterior sample the conditional sampler has visited.

An unbiased model should lead to residuals centered around zero.
The residuals do not have to follow a normal distribution, the $\mathcal N(0,1)$ in the plots is only a rough reference.

![iwres](./iwres.png)

## Population Weighted Residuals (PWRES)

PWRES compare each patient's observations with the population predictive distribution.
Draw $K$ sets of random effects $\eta\sim\mathcal N(0,\Omega)$ (the default is $K=100$) and simulate each patient. For patient $i$:

```math
\mu_i=\mathbb E[f_i],\quad V_i=\operatorname{Cov}(f_i)+\operatorname{diag}\,\mathbb E[g_i^2],\quad L_iL_i^T=V_i,\quad
\mathrm{PWRES}_i=L_i^{-1}(y_i-\mu_i).
```
where the expectations and covariance are estimated from the $K$ simulations.


Subtracting $\mu_i$ and multiplying by $L_i^{-1}$ standardizes the residuals and removes the modeled within-patient correlation. 

The target is mean 0 and variance 1 but normality is not guaranteed for nonlinear models. 

![pwres](./pwres.png)

## Normalized Prediction Distribution Errors (NPDE)

**NPDE** builds on the already computed **PWRES** and applies further transformations to target normality of the residuals.

Residual noise is added the simulations and the noisy simulations are transformed with the same $\mu_i$ and $L_i$:

```math
\tilde z^{(k)}_{ij} = L_i^{-1}(f_{i}^{(k)} + g_{i}^{(k)}\varepsilon_{i}^{(k)}-\mu_{i})
```

We compute the empirical CDF of the $z_{ij}$ evaluated at the observed $\mathrm{PWRES}_{ij}$ and
then apply the $\mathcal N (0, 1)$ inverse CDF:

```math
\mathrm{NPDE}_{ij}=\Phi^{-1}\Big(\tfrac1K\textstyle\sum_k \mathbf 1\{\tilde z^{(k)}_{ij}\le z_{ij}\}\Big)
```

If each observation is a realization of the simulated distribution, _i.e._ if the model is correct, these should 
be approximately standard normal.  

A shifted center indicates bias. Spread or tails that are off indicate misspecified variability.   
Note that probabilities are clipped to $[0.5/K,\,1-0.5/K]$, so small $K$ limits tail resolution.

![npde](./npde.png)

## Visual Predictive Checks (VPC)

For each continuous output and each time bin, compare the observed quantiles with the median and interval of the same quantiles across simulated replicates. 
Simulations come from the fitted population distribution.
Each replicate preserves the observed study design and observation times, draws fresh population random effects, and adds residual noise.  
The bands show the variation of each sample quantile across simulations. The defaults are:
  * `quantiles = [0.05, 0.5, 0.95]`: 5th, 50th and 95th percentiles.
  * `precision = 0.90`: bands around each quantile are central 90% simulation bands: lower bound is the 5th percentile, upper bound is the 95th percentile.

![vpc](./vpc.png)


## MAP against covariates

For each population parameter, for each model covariate, plot the parameter's MAP of each patient against the value of the covariate. A variation of the MAP along the covariate axis indicates a correlation that might be added to the model.

![map-vs-covariates](./map-vs-covariates.png)

## Shrinkage

Shrinkage measures how much the individual estimates are pulled towards the population value.
For each random effect $k$, it compares the spread of the approximate MAP random effects across patients with the fitted standard deviation:

```math
\mathrm{shrinkage}_k = 1-\frac{\mathrm{SD}_i\big(\hat\eta_{ik}\big)}{\sqrt{\hat\Omega_{kk}}}.
```

$\hat\eta_{ik}$ is the approximate MAP of patient $i$, as for IWRES.
`report_shrinkage` returns it in percent.

  * Close to 0: the individual data carry enough information on this parameter.
  * Above 20 to 30 %: the individual estimates are pulled towards the population value. IWRES, MAP against covariates and the correlations between MAP are then unreliable [(Savic & Karlsson, 2009)](https://doi.org/10.1208/s12248-009-9133-0).
  * Negative: possible with few patients, because the spread across patients is itself an estimate.

## Convergence diagnostics

The next diagnostics check that the SAEM estimates are at the maximum likelihood.
They use the conditional samples: call `sample_conditional_distribution` first.

Each population parameter $\Theta_k$ is taken on the scale SAEM works on.

### Complete-data log-likelihood around the estimates

Each parameter $\Theta_k$ is moved around its estimate $\hat\Theta_k$, while the other parameters stay fixed.
At each value, the complete-data log-likelihood is averaged over the $M$ conditional samples $\theta_i^{(m)}$ of each patient, drawn at the estimates:

```math
\sum_{i=1}^N \frac1M\sum_{m=1}^M \log p\big(y_i, \theta_i^{(m)} ; \Theta\big).
```

To change the window around each estimate, call `compute_log_likelihood_around_estimates(relative_width=...)` before the plot.

  * Each curve should peak at the red line, the SAEM estimate.
  * The orange dashed line is the tangent at the estimate. Its slope is the score (next section). It is flat at the maximum.
  * The grey areas are values where $\Omega$ is not positive definite or a variance is negative. A curve stops there.

The complete-data log-likelihood is narrower than the observed-data log-likelihood, so it does not give standard errors.

![log-likelihood-around-estimates](./log-likelihood-around-estimates.png)

### Normalized score

The score is the slope of the observed-data log-likelihood at the estimates.
It is zero at the maximum likelihood.
It is estimated from the conditional samples:

```math
s_k = \sum_{i=1}^N \mathbb E\Big[\partial_{\Theta_k} \log p\big(y_i,\theta_i;\hat\Theta\big) \,\Big|\, y_i\Big].
```

The derivative is computed by finite differences.
The expectation is the mean over the conditional samples of patient $i$.

$s_k$ has a sampling error, so it is never exactly zero.
The normalized score divides it by the standard deviation of this error, estimated from the spread between the $C$ MCMC chains:

```math
z_k = \frac{s_k}{\sqrt{\sum_i \operatorname{Var}_c\big(\bar s_{ick}\big)/C}},
```

where $\bar s_{ick}$ is the mean score of patient $i$ in chain $c$.

  * Within $\pm 1.96$ (grey band): the estimate is compatible with the maximum likelihood.
  * Outside the band: SAEM has probably not converged on this parameter. Run more iterations.

With a single MCMC chain, the samples of a patient are correlated.
The noise is then underestimated, and the normalized score is overestimated.
Use several chains (`nb_chains`).

The values are stored in `normalized_scores`: column `total_score` for $s_k$, column `z_score` for $z_k$.

![normalized-score](./normalized-score.png)

### Fisher information matrix and standard errors

The observed Fisher information matrix is the curvature of the observed-data log-likelihood at the estimates.
Its inverse estimates the covariance of the estimates.
It is computed with Louis' formula, from the conditional samples and on the same scale as the score:

```math
I = -\sum_{i=1}^N \Big( \mathbb E\big[H_i \mid y_i\big] + \operatorname{Cov}\big(s_i \mid y_i\big) \Big),
\qquad \mathrm{SE}_k = \sqrt{\big(I^{-1}\big)_{kk}},
```

where $s_i$ and $H_i$ are the gradient and the Hessian of $\log p(y_i,\theta_i;\Theta)$ at $\hat\Theta$, computed by finite differences.

The figure shows $I_{kl}/\sqrt{|I_{kk} I_{ll}|}$, so that all parameters share one color scale.
Its title gives the number of directions of negative curvature.

  * No direction of negative curvature: the matrix is positive definite, and the standard errors are computed.
  * At least one: the estimates are not at a maximum of the likelihood, and the standard errors are not available. A message names the parameters most involved.
  * A coefficient close to 1 or -1: the data hardly separate the two parameters.

A matrix that is not positive definite has three possible causes:

  * SAEM has not converged: run more iterations.
  * Too few conditional samples: call `sample_conditional_distribution` again.
  * A parameter cannot be estimated from the data, for example a correlation close to 1 or -1 in $\Omega$: simplify the model.

The standard errors are on the scale SAEM works on.

The values are stored in `fisher_information_matrix` and in column `se` of `standard_errors`.

![fisher-information-matrix](./fisher-information-matrix.png)

![standard-errors](./standard-errors.png)

### Distance to the maximum likelihood

This diagnostic gives how far each estimate still is from the maximum likelihood, in standard errors of the estimate.
One Newton step from the estimates gives the remaining move, $I^{-1}s$.
For each parameter, it is divided by the standard error:

```math
d_k = \frac{\big(I^{-1}s\big)_k}{\mathrm{SE}_k}.
```

It needs the standard errors, so it is available only when the Fisher information matrix is positive definite.

  * $|d_k|$ small compared with 1 (dashed lines): the remaining distance is negligible compared with the uncertainty of the estimate.
  * $|d_k|$ close to 1 or above: SAEM stopped too far from the maximum. Run more iterations.
  * The bar is the 95 % uncertainty of $d_k$, from the spread between MCMC chains. If it is wide compared with 1, call `sample_conditional_distribution` again to add conditional samples.

The values are stored in columns `distance_to_maximum` and `distance_to_maximum_sd` of `standard_errors`.

![distance-to-maximum](./distance-to-maximum.png)
