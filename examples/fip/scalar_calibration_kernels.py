"""Published stopping-only scalar calibration kernels; no file I/O."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
def calibrate(stop_x,stop_y,evaluation_x,fallback):
    ok=np.isfinite(stop_x);valid=np.isfinite(evaluation_x)
    assert ok.sum()>=10
    scaler=StandardScaler().fit(stop_x[ok,None]);reg=Ridge(alpha=10).fit(scaler.transform(stop_x[ok,None]),stop_y[ok])
    out=fallback.copy()
    if valid.any(): out[valid]=reg.predict(scaler.transform(evaluation_x[valid,None]))
    return out,dict(n_calibration=int(ok.sum()),x_mean=float(scaler.mean_[0]),x_scale=float(scaler.scale_[0]),coefficient=float(reg.coef_[0]),intercept=float(reg.intercept_),alpha=10.0),ok

LAMBDAS = [0., 1., 3., 10., 30., 100., 300., "pooled"]
def affine(x, y, alpha):
    """StandardScaler(ddof=0) + ridge with unpenalized intercept, closed form."""
    center = float(x.mean())
    scale = float(x.std(ddof=0))
    if scale == 0: scale = 1.
    z = (x-center)/scale
    denominator = float(z@z + alpha)
    coefficient = float(z@(y-y.mean())/denominator) if denominator > 0 else 0.
    b = coefficient/scale
    a = float(y.mean())-b*center
    return dict(a=a, b=b, center=center, scale=scale, coefficient=coefficient,
                intercept=float(y.mean()), alpha=float(alpha), n=len(x))


def apply_fit(fit, x):
    # Standardized evaluation avoids cancellation in small physical units.
    return fit["intercept"] + (x-fit["center"])/fit["scale"]*fit["coefficient"]


def partial(x, y, buckets, pooled, strength):
    records=[]
    for bucket in range(5):
        use=buckets==bucket; xx=x[use]; yy=y[use]; n=len(xx)
        if n<3:
            records.append(dict(**pooled, local_n=n, use_pooled=True,
                                delta_intercept=0., delta_slope=0., strength=strength))
            continue
        center=float(xx.mean()); scale=float(xx.std(ddof=0)) or 1.
        z=(xx-center)/scale
        residual=yy-apply_fit(pooled,xx)
        if strength=="pooled": da,db=0.,0.
        else:
            design=np.column_stack([np.ones(n),z])
            gram=design.T@design+float(strength)*np.eye(2)
            da,db=np.linalg.lstsq(gram,design.T@residual,rcond=None)[0]
        a=pooled["a"]+float(da)-float(db)*center/scale
        b=pooled["b"]+float(db)/scale
        records.append(dict(a=a,b=b,center=center,scale=scale,
                            intercept=float(apply_fit(pooled,np.array([center]))[0])+float(da),
                            coefficient=pooled["b"]*scale+float(db), alpha=None,
                            n=n,local_n=n,use_pooled=False,strength=strength,
                            delta_intercept=float(da),delta_slope=float(db)))
        # For varying x, this is exactly shrinkage of local OLS toward pooled.
        if strength!="pooled" and xx.std()>0:
            local=affine(xx,yy,0.)
            weight=n/(n+float(strength))
            expected=apply_fit(pooled,xx)+weight*(apply_fit(local,xx)-apply_fit(pooled,xx))
            np.testing.assert_allclose(apply_fit(records[-1],xx),expected,rtol=1e-11,atol=1e-13)
    return records


def predict_by_size(fits, x, buckets):
    result=np.empty(len(x))
    for b in range(5):
        use=buckets==b
        result[use]=apply_fit(fits[b],x[use])
    return result


def choose_strength(x,y,buckets,ids,fit_sd,seed):
    """Every inner validation SVE is excluded from all coefficient/scale fits."""
    if min(np.bincount(buckets,minlength=5))<3:
        return "pooled",[],[],"fewer_than_three_eligible_stopping_sves_in_a_size"
    rng=np.random.default_rng(seed); folds=np.empty(len(x),int)
    for b in range(5):
        ix=np.flatnonzero(buckets==b); rng.shuffle(ix)
        folds[ix]=np.arange(len(ix))%3
    errors=np.zeros((len(LAMBDAS),len(x))); splits=[]
    for inner in range(3):
        tr=folds!=inner; va=~tr
        pooled=affine(x[tr],y[tr],10.)
        splits.append(dict(inner_fold=inner,training_ids=ids[tr],validation_ids=ids[va]))
        for li,lam in enumerate(LAMBDAS):
            fits=partial(x[tr],y[tr],buckets[tr],pooled,lam)
            pred=predict_by_size(fits,x[va],buckets[va])
            errors[li,va]=((pred-y[va])/fit_sd[buckets[va]])**2
    losses=np.array([[errors[li,buckets==b].mean() for b in range(5)] for li in range(len(LAMBDAS))])
    average=losses.mean(1); best=float(average.min())
    candidates=np.flatnonzero(np.isclose(average,best,rtol=1e-12,atol=1e-14))
    chosen=int(candidates[-1]) # exact numerical ties favor stronger pooling
    scores=[dict(strength=lam,mean_normalized_mse=average[i],loss_by_size=losses[i]) for i,lam in enumerate(LAMBDAS)]
    return LAMBDAS[chosen],scores,splits,None


def scores(y,p):
    e=p-y; denom=float(((y-y.mean())**2).sum())
    return dict(r2=1-float(e@e)/denom,rmse=float(np.sqrt(np.mean(e*e))),
                mae=float(np.abs(e).mean()),bias=float(e.mean()),
                pearson=float(np.corrcoef(y,p)[0,1]) if p.std()>0 else 0.,
                prediction_sd=float(p.std(ddof=1)),truth_sd=float(y.std(ddof=1)))
def slope(x, y, alpha):
    second = float(np.mean(x*x))
    numerator = float(x @ y)
    denominator = float(x @ x) + alpha * second
    return (numerator / denominator if denominator > 0 else 0., second, numerator, denominator)
