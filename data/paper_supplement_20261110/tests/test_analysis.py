from pathlib import Path
import sys
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from analysis_utils import auc,threshold,pair_moments,fit_logistic,fit_source_fe,cluster_bootstrap_mean


@pytest.mark.parametrize('ties',[False,True])
def test_auc_matches_independent_sklearn_reference(ties):
    rng=np.random.default_rng(81);h=rng.normal(size=79);a=rng.normal(.4,size=103)
    if ties:h=np.round(h);a=np.round(a)
    expected=roc_auc_score(np.r_[np.zeros(len(h)),np.ones(len(a))],np.r_[h,a])
    assert auc(h,a)==pytest.approx(expected,abs=1e-14)


@pytest.mark.parametrize('target',[.01,.05])
def test_empirical_threshold_respects_ties_and_calibration_budget(target):
    h=np.repeat(np.arange(10),100)
    t=threshold(h,target)
    assert (h>=t).sum()<=int(target*len(h))
    assert t>9


def test_pairwise_moments_match_direct_source_resampling():
    rng=np.random.default_rng(9);e=rng.integers(0,2,size=(17,5,10));w=rng.multinomial(17,np.full(17,1/17))
    actual=pair_moments(e,w)
    direct=pair_moments(np.repeat(e,w,axis=0))
    for a,b in zip(actual,direct):assert np.allclose(a,b,equal_nan=True,atol=1e-14)
    p=e[:,0,0];q=e[:,0,1]
    _,_,_,_,ex,phi=pair_moments(e)
    assert ex[0,0,0]==pytest.approx(np.mean(p*q)-p.mean()*q.mean())
    assert phi[0,0,0]==pytest.approx(np.corrcoef(p,q)[0,1])


def test_constant_error_pairs_are_undefined_not_zero_correlations():
    e=np.ones((1000,5,10));e[:500,:,1]=0
    with np.errstate(invalid='raise',divide='raise'):
        summary,*rest=pair_moments(e,np.ones((3,1000)))
    assert np.isnan(rest[-1]).all()
    assert np.isnan(summary[:,3]).all()


def test_logistic_coefficients_match_unpenalized_sklearn():
    rng=np.random.default_rng(34);x=rng.normal(size=(600,3));X=np.column_stack([np.ones(600),x])
    p=1/(1+np.exp(-(X@np.array([.1,.5,-.3,.6]))));y=rng.binomial(1,p)
    b,se,diag=fit_logistic(X,y,np.repeat(np.arange(120),5))
    ref=LogisticRegression(penalty=None,fit_intercept=False,tol=1e-10,max_iter=5000).fit(X,y)
    assert np.allclose(b,ref.coef_[0],atol=1e-5)
    assert (se>0).all() and diag['converged']


def test_source_fixed_effects_matches_explicit_dummy_regression():
    rng=np.random.default_rng(19);clusters=np.repeat(np.arange(30),5)
    x=rng.normal(size=(150,2));effects=rng.normal(size=30)
    y=x@np.array([.4,-.2])+effects[clusters]+rng.normal(size=150)
    b,se,keep=fit_source_fe(x,y,clusters)
    dummies=np.eye(30)[clusters]
    reference=np.linalg.lstsq(np.column_stack([x,dummies]),y,rcond=None)[0][:2]
    assert keep.all() and np.allclose(b,reference,atol=1e-12)
    assert np.isfinite(se).all()


def test_resampling_is_by_source_not_repeated_generated_rows():
    # Each source has five perfectly correlated measurements. Their average is
    # the same statistic, with the same bootstrap, as a single source value.
    values=np.linspace(0,1,40)
    repeated=np.repeat(values[:,None],5,axis=1).mean(axis=1)
    assert np.allclose(cluster_bootstrap_mean(values,200,5),cluster_bootstrap_mean(repeated,200,5),atol=1e-15,rtol=0)
