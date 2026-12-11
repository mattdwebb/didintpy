"""Common-adoption second stage matching DiDInt.jl 0.12.0 development.

First-stage cell regressions are evaluated at the treated post-treatment
population, then regressed on state effects, time effects, and treatment.
"""
import numpy as np
from ._inference import InferenceError
from ._local_effects import coefficients, identified


def common_effect(design, assignment, active, *, cache=True):
    groups, periods = design.counts.shape
    treated = active & (assignment > 0)
    cohorts = np.unique(assignment[treated])
    if len(cohorts) != 1:
        raise InferenceError('undefined_estimand', 'common adoption requires one surviving cohort')
    post = design.times >= cohorts[0]
    memory = design._nuisance_cache if cache else {}
    if 'common_cells' not in memory:
        z = np.column_stack((np.ones(len(design.data)), design.data[design.covariates].to_numpy(float)))
        y = design.data[design.outcome].to_numpy(float)
        cells = {}
        order = np.argsort(design._rowcell, kind='stable')
        slices = np.split(order, np.cumsum(design.n.astype(int))[:-1])
        for cell in np.flatnonzero(design.n):
            rows = slices[cell]
            beta, projection = coefficients(z[rows], y[rows])
            cells[cell] = (beta, projection, z[rows].mean(axis=0))
        memory['common_cells'] = cells
    cells = memory['common_cells']
    n = design.counts
    k = len(design.covariates) + 1
    own = np.zeros((groups, k)); by_time = np.zeros((periods, k)); pooled = np.zeros(k)
    own_n = np.zeros(groups); time_n = np.zeros(periods)
    for s in np.flatnonzero(treated):
        for t in np.flatnonzero(post & (n[s] > 0)):
            x = cells[s * periods + t][2]
            own[s] += n[s, t] * x; by_time[t] += n[s, t] * x
            pooled += n[s, t] * x; own_n[s] += n[s, t]; time_n[t] += n[s, t]
    if not own_n.sum():
        raise InferenceError('undefined_estimand', 'no treated post-treatment cell')
    pooled /= own_n.sum()
    for s in range(groups):
        own[s] = own[s] / own_n[s] if own_n[s] else pooled
    for t in range(periods):
        by_time[t] = by_time[t] / time_n[t] if time_n[t] else pooled
    coordinates = [(s, t) for s in np.flatnonzero(active) for t in range(periods) if n[s, t] > 0]
    state = np.array([s for s, t in coordinates]); time = np.array([t for s, t in coordinates])
    weights = n[state, time]; treatment = (treated[state] & post[time]).astype(float)
    # Eliminate the state effects analytically. Only a periods-by-periods
    # system remains, avoiding a dense design with one column per state.
    wgrid = n * active[:, None]
    dgrid = treated[:, None] * post[None, :]
    mass = wgrid.sum(axis=1)
    inverse = np.divide(1., mass, out=np.zeros_like(mass), where=mass>0)
    state_sum = (wgrid*dgrid).sum(axis=1)
    schur = np.diag(wgrid.sum(axis=0)) - wgrid.T @ (inverse[:, None]*wgrid)
    rhs = (wgrid*dgrid).sum(axis=0) - wgrid.T @ (inverse*state_sum)
    period_effect = np.linalg.lstsq(schur, rhs, rcond=1e-12)[0]
    state_effect = inverse*(state_sum-wgrid@period_effect)
    residual = treatment-state_effect[state]-period_effect[time]
    denominator = np.sum(weights * residual * treatment)
    if denominator <= 1e-11 * np.sum(weights * treatment):
        raise InferenceError('undefined_estimand', 'common-adoption treatment is absorbed by fixed effects')
    loading = weights * residual / denominator
    values = []
    for j, (s, t) in enumerate(coordinates):
        beta, projection, xbar = cells[s * periods + t]
        target = (xbar if post[t] else own[s]) if treated[s] else (by_time[t] if post[t] else pooled)
        if not identified(loading[j] * target, projection):
            raise InferenceError('undefined_estimand', 'common-adoption standardization is unidentified')
        values.append(float(target @ beta))
    design.last_adoption = 'common'
    design.last_support = tuple((design.states[s], design.times[t], int(np.sum(active & ~treated))) for s, t in coordinates)
    design.regression_cells = dict(state=state, time=time, weights=weights,
                                   outcome=np.asarray(values), treatment=treatment)
    return float(loading @ values)
