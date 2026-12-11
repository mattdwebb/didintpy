# Upstream DID-INT verification (11 December 2026)

The fast implementation was executed against Eric Jamieson's current published
`DiDInt.jl` **v0.11.0**, commit `fdaa0b78aec8ea757991c3135070345727f37fc6`.
ATT estimates and complete mean-centered delete-region jackknife standard errors
agree to numerical precision on the new fixtures. The test covers common adoption,
staggered adoption, singleton cohorts, unequal cell counts, and specifications with
and without two covariates. All 54 full-sample and physical deletion estimates are
checked. These fixtures use `ccc="int"`, `agg="sgt"`, `weighting="both"`, never-treated
controls, and a fully re-estimated jackknife (`truejack=true`).

Current upstream `main`, commit `a90db9636e1e55d8f4f4a82d63259035e11015d2`, identifies
itself as **0.12.0**, but that version is not a published release at the audit date.
It changes common adoption to one weighted region/time fixed-effect regression
using all pre-treatment periods. The fast implementation retains its documented
last-pre-period comparison. Therefore it agrees with the development branch on
staggered adoption, but **does not implement its new common-adoption definition**.
For example, the no-covariate common-adoption fixture gives -1.8473486749 in the
fast/released definition and -1.9609142968 under the development definition
(see the CSV files for full precision).

A physical deletion that leaves one cohort causes a fresh upstream 0.12.0 call
to use the common-adoption regression. Upstream's internal staggered-adoption
jackknife retains the staggered aggregation on its surviving terms. Those are
different comparisons; the recorded internal jackknife agrees with the fast
jackknife. All required deletion estimates must remain available in the fast
implementation. No deletion is discarded merely because a cohort disappears.

The new records are in `tests/fixtures/upstream_20261211/`, including source commits,
settings, and checksums. This is numerical validation of the listed specifications,
not validation of every upstream option, analytic covariance, or RI calibration.
Public suite RI retains its own documented plus-one/tie conventions; upstream's
small-support kernel calibration is not being substituted.

Historical comparisons to `ff3d91714d48f6b97c6df4c28de52c07abe22647` remain historical.
No estimator definition was changed in this verification update.

For independent regeneration, use an isolated Julia project with CSV, DataFrames, and the pinned DiDInt checkout, then run `julia --project=<project> tests/generate_upstream_oracle.jl release` (v0.11.0) or `main` (the pinned development checkout). Generated CCC tables are written separately from the frozen reference files.
