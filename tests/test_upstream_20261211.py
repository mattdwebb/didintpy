from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from didintpy import Design

FIX=Path(__file__).parent/'fixtures/upstream_20261211'

@pytest.mark.parametrize('name',['common','staggered','single_cohorts'])
@pytest.mark.parametrize('adjusted',[False,True])
def test_published_didint_release_att_all_deletions_and_jackknife(name,adjusted):
    data=pd.read_csv(FIX/f'{name}.csv')
    ref=pd.read_csv(FIX/'release.csv').query('design==@name and adjusted==@adjusted')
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
            assert full['delete_estimates'][row.deletion-1]==pytest.approx(row.estimate,abs=2e-11)

def test_unreleased_common_adoption_is_a_documented_definition_change():
    release=pd.read_csv(FIX/'release.csv')
    development=pd.read_csv(FIX/'development.csv')
    keys=['design','adjusted','deletion']
    d=release.merge(development,on=keys,suffixes=('_release','_main'))
    common=d.query('design=="common" and deletion==0')
    assert np.all(abs(common.estimate_release-common.estimate_main)>0.1)
    staggered=d.query('design=="staggered"')
    assert np.allclose(staggered.estimate_release,staggered.estimate_main,atol=2e-11,rtol=0)
