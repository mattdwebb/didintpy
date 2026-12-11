from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from didintpy import Design

FIX=Path(__file__).parent/'fixtures/upstream_20261211'

@pytest.mark.parametrize('name',['common','staggered','single_cohorts'])
@pytest.mark.parametrize('adjusted',[False,True])
def test_current_didint_att_physical_samples_and_internal_jackknife(name,adjusted):
    data=pd.read_csv(FIX/f'{name}.csv')
    ref=pd.read_csv(FIX/'development.csv').query('design==@name and adjusted==@adjusted')
    internal=pd.read_csv(FIX/'internal_jackknife.csv').query('design==@name and adjusted==@adjusted and ccc=="int"')
    full=None
    for row in ref.itertuples():
        d=data if row.deletion==0 else data.loc[data.state!=row.deletion]
        design=Design(d,outcome='y',cluster='state',time='time',
            assignment=d.groupby('state').g.first().to_dict(),
            covariates=['x1','x2'] if adjusted else [])
        assert design.point()==pytest.approx(row.estimate,abs=2e-11)
        if row.deletion==0:
            full=design.jackknife()
            assert full['standard_error']==pytest.approx(row.jackknife_se,abs=2e-11)
            assert len(full['delete_estimates'])==8
            assert full['jackknife_df']==7
        else:
            expected=internal.loc[internal.deletion==row.deletion,'estimate'].iloc[0]
            assert full['delete_estimates'][row.deletion-1]==pytest.approx(expected,abs=2e-11)

def test_common_adoption_changes_released_target_but_not_staggered():
    release=pd.read_csv(FIX/'release.csv')
    development=pd.read_csv(FIX/'development.csv')
    keys=['design','adjusted','deletion']
    d=release.merge(development,on=keys,suffixes=('_release','_main'))
    common=d.query('design=="common" and deletion==0')
    assert np.all(abs(common.estimate_release-common.estimate_main)>0.1)
    staggered=d.query('design=="staggered"')
    assert np.allclose(staggered.estimate_release,staggered.estimate_main,atol=2e-11,rtol=0)

@pytest.mark.parametrize('adjusted',[False,True])
def test_sparse_common_grid_and_every_internal_deletion(adjusted):
    data=pd.read_csv(FIX/'common_sparse.csv')
    ref=pd.read_csv(FIX/'internal_jackknife.csv').query('design=="common_sparse" and adjusted==@adjusted')
    design=Design(data,outcome='y',cluster='state',time='time',
        assignment=data.groupby('state').g.first().to_dict(),covariates=['x1','x2'] if adjusted else [])
    jk=design.jackknife()
    assert jk['diagnostics']['status']=='ok'
    assert jk['estimate']==pytest.approx(ref.loc[ref.deletion==0,'estimate'].iloc[0],abs=2e-11)
    assert jk['standard_error']==pytest.approx(ref.loc[ref.deletion==0,'jackknife_se'].iloc[0],abs=2e-11)
    np.testing.assert_allclose(jk['delete_estimates'],ref.loc[ref.deletion>0,'estimate'],atol=2e-11,rtol=0)
    np.testing.assert_allclose(jk['delete_estimates'],design.jackknife(engine='reference')['delete_estimates'],atol=2e-11,rtol=0)

def _common_ri(adjusted):
    data=pd.read_csv(FIX/'common.csv')
    design=Design(data,outcome='y',cluster='state',time='time',
        assignment=data.groupby('state').g.first().to_dict(),covariates=['x1','x2'] if adjusted else [])
    assignments=pd.read_csv(FIX/'common_assignments.csv',header=None).to_numpy()
    return design.randomization_inference(assignments=assignments)

@pytest.mark.parametrize('adjusted',[False,True])
def test_common_ri_matches_official_draws_and_hit_counts(adjusted):
    result=_common_ri(adjusted)
    ref=pd.read_csv(FIX/'common_ri.csv').query('adjusted==@adjusted and draw>0')
    summary=pd.read_csv(FIX/'common_ri_summary.csv').query('adjusted==@adjusted').iloc[0]
    np.testing.assert_allclose(result['statistics'],ref.estimate,atol=2e-11,rtol=0)
    assert result['hits']==summary.hits
    assert result['p_value']==summary.p_value

def test_common_ri_serial_parallel():
    from concurrent.futures import ProcessPoolExecutor
    serial=_common_ri(True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        parallel=list(pool.map(_common_ri,[True,True]))
    for result in parallel:
        np.testing.assert_array_equal(result['statistics'],serial['statistics'])
        assert result['p_value']==serial['p_value']
