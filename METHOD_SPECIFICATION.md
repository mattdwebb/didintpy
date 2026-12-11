# DID-INT method specification

`Design` supports absorbing cluster-level adoption, never-treated controls, and
unweighted microdata. Zero denotes never treated. With covariates, each state-year
outcome regression is evaluated at the relevant treated population's covariate
means. Unidentified required contrasts fail explicitly.

## Common adoption

When all treated states adopt together, the default uses Eric Jamieson's
development 0.12.0 definition: one weighted regression over all available
state-year cells, with state effects, year effects, and absorbing treatment.
The weights are observation counts. The integrated evaluation points and pinned
source are described in [COMPARATOR_VERSION.md](COMPARATOR_VERSION.md).
This coefficient replaces the previous last-pre-period aggregation for common
adoption. Its support is reported as regression cells, not fabricated ATT(s,t)
terms.

## Staggered adoption

For treated state s at post period t, the baseline b is the last observed period
before its adoption. Evaluate the treated and eligible control outcome models
at s's post-period mean covariates at both dates. Subtract the control average
change from the treated change. Controls receive weights N[c,t]+N[c,b],
normalized within the comparison; the scalar averages estimable ATT(s,t) terms
with weights N[s,t], normalized over surviving terms.

## Deletion and reassignment

Deletions retain the originating adoption rule, re-estimate the supported
nuisance model, and recompute weights. A staggered analysis remains staggered
when a cohort disappears; a fresh call on that subset selects common adoption.
External deletion runners can use `adoption="staggered"` to retain the parent
rule. The suite handles this automatically. All G deletion estimates are
required for the mean-centered jackknife, with t(G-1) inference.

Reassignment rebuilds treatment-dependent standardization and support. Native
analytic aggregate covariance remains unsupported. Coefficient RI retains the
inclusive two-sided tail and plus-one p-value, (1 + hits)/(B + 1), with B distinct
nonobserved assignments. The upstream small-support kernel calibration is not
used.
