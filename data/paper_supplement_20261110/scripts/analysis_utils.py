"""Numerical definitions used by the supplement; no model inference or network."""
from __future__ import annotations
import hashlib, json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm


def stable_seed(seed, name):
    return int(hashlib.sha256(f'{seed}:{name}'.encode()).hexdigest()[:16],16)


def auc(human, ai):
    human=np.sort(np.asarray(human,float));ai=np.asarray(ai,float)
    return float((np.searchsorted(human,ai,'left')+np.searchsorted(human,ai,'right')).sum()/(2*len(human)*len(ai)))


def threshold(human, target):
    h=np.sort(np.asarray(human,float)); allowed=int(np.floor(target*len(h)+1e-12))
    return float(np.nextafter(h[len(h)-allowed-1],np.inf))


def rule(human, ai):
    raw_auc=auc(human,ai);direction=-1 if raw_auc<.5 else 1
    return direction,np.array([threshold(direction*human,f) for f in [.01,.05]]),raw_auc


def quantiles(values):
    x=np.asarray(values,float);x=x[np.isfinite(x)]
    if not len(x): return {'n':0}
    q=np.quantile(x,[0,.05,.25,.5,.75,.95,1])
    return dict(n=len(x),mean=float(x.mean()),std=float(x.std()),**dict(zip(['min','p05','p25','median','p75','p95','max'],map(float,q))))


def cluster_bootstrap_mean(values, replicates, seed):
    x=np.asarray(values,float)
    if x.ndim==1:x=x[:,None]
    rng=np.random.default_rng(seed);draws=[]
    for start in range(0,replicates,100):
        weights=rng.multinomial(len(x),np.full(len(x),1/len(x)),size=min(100,replicates-start)).astype(float)
        draws.append(weights@x/len(x))
    return np.concatenate(draws)


def pair_moments(errors, weights=None):
    """n sources x generators x scorers; each source is one resampling cluster."""
    e=np.asarray(errors,float);n,g,s=e.shape
    if weights is None: weights=np.ones((1,n))
    weights=np.atleast_2d(weights).astype(float);weights=weights/weights.sum(axis=1,keepdims=True)
    a,b=np.triu_indices(s,1)
    marg=(weights@e.reshape(n,-1)).reshape(len(weights),g,s)
    marg=np.clip(marg,0.,1.)
    marg[np.isclose(marg,0.,atol=1e-14,rtol=0)]=0.
    marg[np.isclose(marg,1.,atol=1e-14,rtol=0)]=1.
    joint=(weights@(e[:,:,a]*e[:,:,b]).reshape(n,-1)).reshape(len(weights),g,len(a))
    expected=marg[:,:,a]*marg[:,:,b];excess=joint-expected
    den=np.sqrt(marg[:,:,a]*(1-marg[:,:,a])*marg[:,:,b]*(1-marg[:,:,b]))
    phi=np.divide(excess,den,out=np.full_like(excess,np.nan),where=den>0)
    all_miss=(weights@e.all(axis=2).mean(axis=1))
    at_least_five=(weights@(e.sum(axis=2)>=5).mean(axis=1))
    mean_phi=np.divide(np.nansum(phi,axis=(1,2)),np.isfinite(phi).sum(axis=(1,2)),out=np.full(len(weights),np.nan),where=np.isfinite(phi).sum(axis=(1,2))>0)
    summary=np.column_stack([all_miss,at_least_five,excess.mean(axis=(1,2)),mean_phi,np.prod(marg,axis=2).mean(axis=1)])
    return summary,marg,joint,expected,excess,phi


def cluster_covariance(X, residual, bread, clusters, absorbed=0):
    _,group=np.unique(np.asarray(clusters),return_inverse=True);G=group.max()+1
    scores=np.zeros((G,X.shape[1]));np.add.at(scores,group,X*residual[:,None])
    n,k=X.shape; correction=G/(G-1)*(n-1)/(n-k-absorbed)
    return bread@(scores.T@scores)@bread*correction


def fit_logistic(X,y,clusters):
    X=np.asarray(X,float);y=np.asarray(y,float)
    def fun(beta):
        eta=X@beta
        return np.logaddexp(0,eta).sum()-y@eta
    def jac(beta): return X.T@(expit(X@beta)-y)
    fit=minimize(fun,np.zeros(X.shape[1]),jac=jac,method='BFGS',options={'gtol':1e-8,'maxiter':500})
    b=fit.x;mu=expit(X@b);H=X.T@((mu*(1-mu))[:,None]*X)
    rank=np.linalg.matrix_rank(H);gradient=float(np.max(np.abs(jac(b))))
    if rank<X.shape[1] or gradient>1e-4:
        raise ValueError(f'Logistic model not identified/converged: rank={rank}, gradient={gradient}, {fit.message}')
    bread=np.linalg.inv(H);cov=cluster_covariance(X,y-mu,bread,clusters)
    se=np.sqrt(np.maximum(np.diag(cov),0))
    return b,se,{'converged':True,'max_gradient':gradient,'iterations':int(fit.nit),'hessian_condition':float(np.linalg.cond(H))}


def fit_source_fe(X,y,clusters):
    _,group=np.unique(clusters,return_inverse=True);G=group.max()+1
    counts=np.bincount(group);sx=np.zeros((G,X.shape[1]));sy=np.zeros(G)
    np.add.at(sx,group,X);np.add.at(sy,group,y)
    X=X-sx[group]/counts[group,None];y=y-sy[group]/counts[group]
    keep=np.ptp(X,axis=0)>1e-12;X=X[:,keep]
    if np.linalg.matrix_rank(X)!=X.shape[1]: raise ValueError('Rank-deficient source FE model')
    bread=np.linalg.inv(X.T@X);beta=bread@X.T@y
    cov=cluster_covariance(X,y-X@beta,bread,clusters,absorbed=G)
    return beta,np.sqrt(np.maximum(np.diag(cov),0)),keep


def standardized(x):
    x=np.asarray(x,float);sd=x.std()
    return (x-x.mean())/sd if sd>1e-12 else np.zeros_like(x)
