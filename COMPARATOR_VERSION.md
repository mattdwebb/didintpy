# Current upstream DID-INT agreement

The default common-adoption calculation now matches Eric Jamieson's DiDInt.jl
development version 0.12.0, commit
`a90db9636e1e55d8f4f4a82d63259035e11015d2` (verified 11 December 2026).
When all treated states adopt together, one regression of state-year first-stage
outcomes on state effects, year effects, and treatment uses all available periods,
weighted by state-year observation counts.

With integrated covariates, each treated post-treatment cell is evaluated at its
own covariate mean. A treated state's pre-treatment cells use its weighted
post-treatment mean; control post-treatment cells use the treated mean in that
period, and control pre-treatment cells use the pooled treated post-treatment
mean. These values are recomputed under every assignment and deletion.

Staggered adoption retains the supported ATT(s,t) aggregation. Jackknife deletions
retain the originating analysis rule: if a staggered cohort disappears, the
surviving terms and weights are recomputed within that aggregation. A fresh call
on that reduced, single-cohort dataset automatically selects common adoption.
For an external deletion runner, `adoption="staggered"` (Stata:
`adoption(staggered)`) explicitly retains the parent rule. The suite does this
automatically. The jackknife still requires all G deletions, uses mean-deletion
centering and t(G-1), and fails explicitly when a required estimate is unavailable.

Common adoption reports a regression coefficient and regression-cell information;
it does not manufacture ATT(s,t) subaggregates. Underidentified standardization
or an absorbed treatment indicator fails explicitly. The regression is evaluated
through a period-sized normal-equation system after eliminating state effects;
it does not build a dense dummy matrix with one column per state.

## Verification

Independent references execute the pinned official Julia code. The 54 physical
full/deleted samples verify common adoption, staggered adoption, and singleton
cohorts with and without covariates. Internal upstream deletion vectors are also
captured directly, avoiding confusion between a jackknife deletion and a fresh
single-cohort analysis. These include incomplete common-adoption grids and all
eight deletions. Shared reference assignments verify assignment-specific
standardization and coefficient-RI hit counts.

The numerical regressions use synthetic fixtures under
`tests/fixtures/upstream_20261211/`; `PROVENANCE.json` records the source and file
hashes. `internal_jackknife.csv` contains 99 full/deletion rows (72 integrated
cases checked in every language and 27 extra R CCC cases). R additionally checks
72 physical full/deletion cases across its four supported CCC restrictions.
All ATT and jackknife-SE comparisons use an absolute tolerance of 2e-11.

`tests/generate_common_oracle.jl` regenerates the new internal-deletion and
shared-assignment references with the pinned Julia package installed in an
isolated project. It records the inputs to the official SE routine without
changing estimator, deletion, or filtering calculations. Generated files are
separate from the frozen fixtures.

The published v0.11.0 reference remains in `release.csv` as historical evidence.
Common-adoption results intentionally differ from that release: for example,
the no-covariate common fixture changes from -1.8473486749 to -1.9609142968.
Staggered estimates retain their previous definition.

Native analytic aggregate SEs remain unsupported in the fast adapter. The suite
retains its inclusive-tail, plus-one RI calibration; no agreement with upstream's
small-support kernel p-values is claimed. The verified interfaces retain
never-treated controls, unweighted microdata, and their existing supported CCC
specifications. Broader upstream options are not implied.
