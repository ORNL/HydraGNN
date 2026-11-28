"""Prespecified point-estimator uncertainty diagnostics; no surrogate fitting.

All writes stay beside this script. The observed-input lane is descriptive;
the two simulation lanes state their generating assumptions explicitly.
"""
import os
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr, digamma
from scipy import sparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT/'revision_restart_2026_10_05/new_studies'
CASES = ['lcf_fs','lcf_wp','hcf_fs','hcf_wp']
SIZES = [125,177,250,354,500]
C = np.sqrt(6)/np.pi
GAMMA = float(np.euler_gamma)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def write_json(path,x):
    Path(path).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def stats_matrix(x):
    """Exact production quantile recut for complete finite B by N matrices."""
    x=np.asarray(x,dtype=float)
    if x.ndim==1:x=x[None,:]
    assert x.ndim==2 and np.isfinite(x).all() and x.shape[1]>=2
    B,N=x.shape
    threshold=x.mean(1)+x.std(1,ddof=1)
    nominal=(x>threshold[:,None]).sum(1)
    q=np.clip(1-nominal/N,0,.99)
    ordered=np.sort(x,axis=1)
    pos=(N-1)*q;lo=np.floor(pos).astype(int);hi=np.ceil(pos).astype(int)
    cut=ordered[np.arange(B),lo]*(hi-pos)+ordered[np.arange(B),hi]*(pos-lo)
    same=lo==hi;cut[same]=ordered[np.arange(B)[same],lo[same]]
    selected=x>cut[:,None];k=selected.sum(1)
    mu=np.divide(np.where(selected,x,0).sum(1),k,out=np.full(B,np.nan),where=k>0)
    ss=np.where(selected,x-mu[:,None],0)
    sd=np.sqrt(np.divide((ss*ss).sum(1),k-1,out=np.full(B,np.nan),where=k>1))
    beta=C*sd;loc=mu-GAMMA*beta
    valid=(k>=4)&np.isfinite(beta)&(beta>0)
    estimate=mu+beta*np.log(np.maximum(k,1));estimate[~valid]=np.nan
    return {'estimate':estimate,'k':k,'mean':mu,'sd':sd,'beta':beta,'loc':loc,
            'literal_threshold':threshold,'quantile_threshold':cut,'nominal_k':nominal,
            'valid':valid,'literal_recut_count_diff':k-nominal}

def conditional_q(p,t,b=1.):
    p=np.asarray(p)
    return -b*np.log(-np.log1p(-(1-p)*(-np.expm1(-t)))/t)

QX,QW=np.polynomial.legendre.leggauss(256)
QX=(QX+1)/2;QW=QW/2

def conditional_max_mean(k,t,b=1.):
    # Avoid cancellation in 1 - x**(1/k).
    sf=-np.expm1(np.log(QX)/k)
    val=-b*np.log(-np.log1p(-sf*(-np.expm1(-t)))/t)
    return float(val@QW)

def load_fitter():
    path=OLD/'threshold_gof/run_independent_threshold_tail.py'
    spec=importlib.util.spec_from_file_location('verified_conditional_tail',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def moment_estimate(y,k,lookup):
    e=float(np.mean(y));s=float(np.std(y,ddof=1));r=s/e
    ratios=lookup.sd_over_excess_mean.to_numpy()
    if not ratios[0]<=r<=ratios[-1]:return np.nan,np.nan,np.nan
    a=float(np.interp(r,ratios,lookup.a_standardized_threshold))
    ee=float(np.interp(a,lookup.a_standardized_threshold,lookup.conditional_excess_mean))
    b=e/ee
    return conditional_max_mean(k,np.exp(-a),b),-a*b,b

def numerical_checks():
    rng=np.random.default_rng(329)
    rows=[]
    for N in [5,6,30,83,1883]:
        for ties in [False,True]:
            x=rng.normal(size=(12,N));x=np.round(x,1) if ties else x
            v=stats_matrix(x)
            for j,y in enumerate(x):
                q=np.clip(1-np.mean(y>y.mean()+y.std(ddof=1)),0,.99)
                tail=y[y>np.quantile(y,q,method='linear')]
                assert len(tail)==v['k'][j]
                if len(tail)>=4 and tail.std(ddof=1)>0:
                    expected=tail.mean()+C*tail.std(ddof=1)*np.log(len(tail))
                    assert np.isclose(expected,v['estimate'][j],rtol=1e-12,atol=1e-12)
    for k in [5,6,16,48,137,394]:
        got=conditional_max_mean(k,1e-10)
        expected=float(digamma(k+1)+GAMMA)
        rows.append({'k':k,'exponential_limit_mean':got,'exact_Hk':expected,'absolute_error':abs(got-expected)})
        assert abs(got-expected)<2e-5
    return {'production_selector_matches_scalar_reference':True,'exponential_limit_checks':rows}

def conditional_simulation(B,seed):
    """Fit one selected sample; assess a separate independent maximum."""
    fitter=load_fitter();lookup=pd.read_csv(OLD/'threshold_gof/conditional_gumbel_inversion_lookup.csv')
    rng=np.random.default_rng(seed);rows=[]
    for a in [-2.,0.,2.]:
        t=float(np.exp(-a));true_loc=-a;true_beta=1.
        for k in [5,6,16,48,137,394]:
            expected=conditional_max_mean(k,t)
            for r in range(B):
                y=conditional_q(rng.random(k),t)
                # One independent target population maximum, generated exactly by inverse CDF.
                independent_max=float(conditional_q(rng.random()**(1/k),t))
                mu=float(y.mean());sd=float(y.std(ddof=1));f=fitter.fit(y)
                estimate=conditional_max_mean(k,f['t'],f['scale'])
                mm,mloc,mbeta=moment_estimate(y,k,lookup)
                rows.append({'a':a,'k':k,'replicate':r,'true_location':true_loc,'true_scale':true_beta,
                             'true_expected_maximum':expected,'independent_maximum':independent_max,
                             'original':mu+C*sd*np.log(k),'conditional_mle':estimate,'conditional_moments':mm,
                             'mle_location':-f['a']*f['scale'],'mle_scale':f['scale'],
                             'moment_location':mloc,'moment_scale':mbeta,
                             'mle_boundary':f['boundary'],'mle_exponential_boundary':f['exponential_limit_boundary'],
                             'mle_success':f['optimization_success']})
            print('CONDITIONAL',a,k,B,flush=True)
    df=pd.DataFrame(rows);df.to_csv(HERE/'conditional_simulation_replicates.csv',index=False)
    summary=[]
    for (a,k),d in df.groupby(['a','k']):
        for method in ['original','conditional_mle','conditional_moments']:
            z=d[np.isfinite(d[method])];err=z[method]-z.true_expected_maximum
            pe=z[method]-z.independent_maximum
            summary.append({'a':a,'k':k,'method':method,'B':len(d),'valid':len(z),
                'bias_to_expected_maximum':float(err.mean()),'bias_mcse':float(err.std(ddof=1)/np.sqrt(len(z))),
                'rmse_to_expected_maximum':float(np.sqrt(np.mean(err**2))),
                'rmse_to_independent_maximum':float(np.sqrt(np.mean(pe**2))),
                'oracle_rmse_to_independent_maximum_same_valid_rows':float(np.sqrt(np.mean((z.true_expected_maximum-z.independent_maximum)**2))),
                'estimate_q025':float(z[method].quantile(.025)),'estimate_q975':float(z[method].quantile(.975)),
                'true_expected_maximum':float(d.true_expected_maximum.iloc[0]),
                'mle_location_sd':float(d.mle_location.std(ddof=1)),'mle_scale_sd':float(d.mle_scale.std(ddof=1)),
                'mle_expected_maximum_sd':float(d.conditional_mle.std(ddof=1)),
                'mle_location_q025':float(d.mle_location.quantile(.025)),'mle_location_q975':float(d.mle_location.quantile(.975)),
                'mle_boundary_fraction':float(d.mle_boundary.mean()),'mle_failed_fraction':float((~d.mle_success).mean())})
    sd=pd.DataFrame(summary);sd.to_csv(HERE/'conditional_simulation_summary.csv',index=False)
    return df,sd

def observed_stability(B,seed):
    arrays=np.load(OLD/'spatial_dependence/inputs.npz',allow_pickle=False)
    manifest=json.loads((OLD/'spatial_dependence/input_manifest.json').read_text())
    truth=pd.read_csv(OLD/'final_repeated_evaluation/gnn/predictions_long.csv')
    truth=truth[truth['repeat']==0].drop_duplicates(['dataset_idx','case'])
    assert len(truth)==940*4
    spread=truth.groupby(['size_um','case']).truth.std().to_dict()
    rng=np.random.default_rng(seed);summary=[];deleted=[];boot_summaries=[]
    for meta in manifest['selected']:
        i=meta['sve_id'];size=meta['size_um'];Y=arrays['peak_'+str(i)];N=len(Y)
        # Same resampled grain identities for all four cases; preserve cross-case pairing.
        indices=rng.integers(0,N,size=(B,N))
        base_idx=np.arange(N-1)[None,:]
        delete_idx=base_idx+(base_idx>=np.arange(N)[:,None])
        for c,case in enumerate(CASES):
            x=Y[:,c];base=stats_matrix(x);v=stats_matrix(x[indices]);j=stats_matrix(x[delete_idx])
            gt=float(x.max());baseline=float(base['estimate'][0]);den=spread[size,case]
            assert np.isclose(gt,truth[(truth.dataset_idx==i)&(truth.case==case)].truth.iloc[0],rtol=1e-12)
            valid=v['valid'];zz=v['estimate'][valid]
            q=np.quantile(zz,[.025,.5,.975]) if len(zz) else np.full(3,np.nan)
            e=j['estimate']-baseline;maxgrain=int(np.argmax(x))
            record={'sve_id':i,'size_um':size,'case':case,'N':N,'observed_k':int(base['k'][0]),
                'observed_maximum':gt,'original_map':baseline,'within_size_maximum_sd_940':den,
                'B':B,'bootstrap_valid':int(valid.sum()),'bootstrap_valid_fraction':float(valid.mean()),
                'bootstrap_median_k':float(np.median(v['k'])),'bootstrap_q025':float(q[0]),'bootstrap_median':float(q[1]),
                'bootstrap_q975':float(q[2]),'bootstrap_width_over_within_size_sd':float((q[2]-q[0])/den),
                'bootstrap_mean_shift_over_within_size_sd':float((zz.mean()-baseline)/den) if len(zz) else np.nan,
                'bootstrap_recut_count_diff_fraction':float(np.mean(v['literal_recut_count_diff']!=0)),
                'delete_one_valid':int(j['valid'].sum()),'delete_max_estimate':float(j['estimate'][maxgrain]),
                'delete_max_shift_over_within_size_sd':float(e[maxgrain]/den),
                'delete_one_largest_abs_shift_over_within_size_sd':float(np.nanmax(np.abs(e))/den) if np.isfinite(e).any() else np.nan}
            summary.append(record)
            for g in range(N):deleted.append({'sve_id':i,'size_um':size,'case':case,'deleted_grain':g,'deleted_is_max':g==maxgrain,
                'selected_count':int(j['k'][g]),'estimate':j['estimate'][g],'shift_over_within_size_sd':e[g]/den})
            for b in range(B):boot_summaries.append({'sve_id':i,'size_um':size,'case':case,'replicate':b,
                'estimate':v['estimate'][b],'k':int(v['k'][b]),'location':v['loc'][b],'scale':v['beta'][b]})
        print('OBSERVED',i,N,flush=True)
    sd=pd.DataFrame(summary);sd.to_csv(HERE/'observed_stability_per_sve.csv',index=False)
    pd.DataFrame(deleted).to_csv(HERE/'observed_delete_one.csv',index=False)
    pd.DataFrame(boot_summaries).to_csv(HERE/'observed_iid_resampling_replicates.csv',index=False)
    grouped=sd.groupby(['size_um','case']).agg(n_sves=('sve_id','size'),median_selected_count=('observed_k','median'),
        median_bootstrap_valid_fraction=('bootstrap_valid_fraction','median'),
        min_bootstrap_valid_fraction=('bootstrap_valid_fraction','min'),
        median_resampling_width_over_within_size_sd=('bootstrap_width_over_within_size_sd','median'),
        median_delete_max_shift_over_within_size_sd=('delete_max_shift_over_within_size_sd','median'),
        median_largest_delete_one_shift_over_within_size_sd=('delete_one_largest_abs_shift_over_within_size_sd','median')).reset_index()
    grouped.to_csv(HERE/'observed_stability_summary.csv',index=False)
    return sd,grouped

def graph_dependence(B,seed):
    arrays=np.load(OLD/'spatial_dependence/inputs.npz',allow_pickle=False)
    manifest=json.loads((OLD/'spatial_dependence/input_manifest.json').read_text())
    rng=np.random.default_rng(seed);rows=[];verification=[]
    chosen=[next(m for m in manifest['selected'] if m['size_um']==s) for s in SIZES]
    for meta in chosen:
        i=meta['sve_id'];size=meta['size_um'];N=meta['N'];edge=arrays['edges_'+str(i)]
        er=np.r_[edge[:,0],edge[:,1],np.arange(N)];ec=np.r_[edge[:,1],edge[:,0],np.arange(N)]
        A=sparse.csr_matrix((np.ones(len(er)),(er,ec)),shape=(N,N))
        degree=np.asarray(A.sum(1)).ravel();H=sparse.diags(1/np.sqrt(degree))@A
        K=H@H.T;edge_cov=np.asarray(K[edge[:,0],edge[:,1]]).ravel()
        assert np.allclose(K.diagonal(),1.)
        for rho in [0.,.35,.7]:
            marginal_sum=marginal_sq=0.;total=0;normal_sum=normal_sq=0.
            for start in range(0,B,100):
                b=min(100,B-start)
                z=np.sqrt(1-rho)*rng.standard_normal((b,N))+np.sqrt(rho)*(H@rng.standard_normal((N,b))).T
                p=np.clip(ndtr(z),1e-14,1-1e-14);x=-np.log(-np.log(p))
                v=stats_matrix(x);maximum=x.max(1)
                for r in range(b):rows.append({'size_um':size,'sve_graph_id':i,'N':N,'rho':rho,'replicate':start+r,
                    'original_map':v['estimate'][r],'selected_k':int(v['k'][r]),'realized_maximum':maximum[r],
                    'iid_analytic_expected_maximum':GAMMA+np.log(N)})
                marginal_sum+=x.sum();marginal_sq+=(x*x).sum();total+=x.size;normal_sum+=z.sum();normal_sq+=(z*z).sum()
            verification.append({'size_um':size,'N':N,'rho':rho,'B':B,'normal_marginal_mean':normal_sum/total,
                'normal_marginal_variance':normal_sq/total-(normal_sum/total)**2,
                'gumbel_marginal_mean':marginal_sum/total,'gumbel_marginal_variance':marginal_sq/total-(marginal_sum/total)**2,
                'true_gumbel_mean':GAMMA,'true_gumbel_variance':np.pi**2/6,
                'mean_adjacent_latent_correlation':float(rho*edge_cov.mean()),
                'max_adjacent_latent_correlation':float(rho*edge_cov.max()),'latent_variance_exactly_one':True})
            print('DEPENDENCE',size,rho,N,B,flush=True)
    df=pd.DataFrame(rows);df.to_csv(HERE/'graph_scenario_replicates.csv',index=False)
    vf=pd.DataFrame(verification);vf.to_csv(HERE/'graph_scenario_marginal_verification.csv',index=False)
    summary=[]
    for (size,rho),d in df.groupby(['size_um','rho']):
        z=d[np.isfinite(d.original_map)];e=z.original_map-z.realized_maximum
        meanmax=float(d.realized_maximum.mean());mcse=float(d.realized_maximum.std(ddof=1)/np.sqrt(len(d)))
        # Reference expectation uses all independent simulated populations, not only successful estimates.
        summary.append({'size_um':size,'rho':rho,'N':int(d.N.iloc[0]),'B':len(d),'valid':len(z),'valid_fraction':len(z)/len(d),
            'median_selected_k':float(d.selected_k.median()),'scenario_expected_maximum_MC':meanmax,'expected_maximum_MCSE':mcse,
            'iid_expected_maximum':float(d.iid_analytic_expected_maximum.iloc[0]),
            'scenario_minus_iid_expected_maximum':meanmax-float(d.iid_analytic_expected_maximum.iloc[0]),
            'map_mean_successful':float(z.original_map.mean()),'same_population_map_minus_actual_max_bias':float(e.mean()),
            'same_population_bias_MCSE':float(e.std(ddof=1)/np.sqrt(len(z))),
            'same_population_rmse':float(np.sqrt(np.mean(e**2))),
            'map_sd_successful':float(z.original_map.std(ddof=1)),
            'actual_max_sd_all':float(d.realized_maximum.std(ddof=1)),
            'mean_adjacent_latent_correlation':float(vf[(vf.size_um==size)&(vf.rho==rho)].mean_adjacent_latent_correlation.iloc[0])})
    sd=pd.DataFrame(summary);sd.to_csv(HERE/'graph_scenario_summary.csv',index=False)
    return df,sd

def plots(cs,obs,dep):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    labels={'original':'Original moment map','conditional_mle':'Conditional likelihood','conditional_moments':'Conditional moments'}
    for ax,a in zip(axes,[-2.,0.,2.]):
        d=cs[cs.a==a]
        for method in labels:
            q=d[d.method==method]
            ax.plot(q.k,q.rmse_to_expected_maximum,'o-',label=labels[method])
        ax.set_xscale('log');ax.set_xlabel('Selected sample count');ax.set_ylabel('RMSE of expected maximum estimate');ax.set_title(f'Fixed standardized threshold a = {a:g}')
    axes[0].legend(fontsize=8);fig.suptitle('Independent-fit conditional Gumbel simulation (scale = 1)')
    fig.savefig(HERE/'conditional_point_estimator_rmse.png',dpi=170);fig.savefig(HERE/'conditional_point_estimator_rmse.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for case in CASES:
        q=obs[obs.case==case];axes[0].plot(q.size_um,q.median_resampling_width_over_within_size_sd,'o-',label=case.upper().replace('_','/'))
        axes[1].plot(q.size_um,q.median_bootstrap_valid_fraction,'o-')
    axes[0].set_ylabel('Median 95% resampling span / within-size SD');axes[0].legend(fontsize=8)
    axes[1].set_ylabel('Median valid resample fraction');axes[1].set_ylim(0,1.03)
    for ax in axes:ax.set_xlabel('SVE size (micrometers)')
    fig.suptitle('Observed-input iid resampling sensitivity; not confidence or prediction intervals')
    fig.savefig(HERE/'observed_resampling_sensitivity.png',dpi=170);fig.savefig(HERE/'observed_resampling_sensitivity.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for rho in [0.,.35,.7]:
        q=dep[dep.rho==rho];axes[0].errorbar(q.size_um,q.scenario_minus_iid_expected_maximum,yerr=1.96*q.expected_maximum_MCSE,fmt='o-',label=f'rho = {rho:g}')
        axes[1].errorbar(q.size_um,q.same_population_map_minus_actual_max_bias,yerr=1.96*q.same_population_bias_MCSE,fmt='o-')
    for ax in axes:ax.axhline(0,color='.6',ls='--');ax.set_xlabel('Graph source SVE size (micrometers)')
    axes[0].set_ylabel('Scenario expected max minus iid formula');axes[1].set_ylabel('Original map minus same-population maximum')
    axes[0].legend();fig.suptitle('Graph Gaussian-copula scenarios with identical standard Gumbel margins')
    fig.savefig(HERE/'graph_dependence_sensitivity.png',dpi=170);fig.savefig(HERE/'graph_dependence_sensitivity.pdf');plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--conditional-reps',type=int,default=600)
    ap.add_argument('--observed-reps',type=int,default=1000);ap.add_argument('--graph-reps',type=int,default=4000)
    ap.add_argument('--lane',choices=['all','conditional','observed','graph','summarize'],default='all');args=ap.parse_args()
    start=time.perf_counter();seed=2026111503
    paths=[Path(__file__),OLD/'spatial_dependence/inputs.npz',OLD/'spatial_dependence/input_manifest.json',
           OLD/'threshold_gof/run_independent_threshold_tail.py',OLD/'threshold_gof/conditional_gumbel_inversion_lookup.csv',
           OLD/'final_repeated_evaluation/gnn/predictions_long.csv']
    protocol={'created_before_results':True,'seed':seed,'case_order':CASES,'conditional_reps':args.conditional_reps,
      'observed_reps':args.observed_reps,'graph_reps':args.graph_reps,'source_hashes':{str(p):sha(p) for p in paths},
      'conditional_simulation':'Known threshold u=0, scale=1, a=-2,0,2; k=5,6,16,48,137,394. Independent selected fitting sample and independent target maximum. Original moment map, conditional MLE finite-count expectation, conditional moment inversion. Record weakly identified/boundary parent fits and functional uncertainty separately. No empirical SVE performance claim.',
      'observed_stability':'Forty preselected training SVEs, all four cases. Exact production adaptive selector recomputed under every leave-one-grain deletion and iid grain-resample. Same resample identities across four cases. Report validity and central 95 percent resampling span divided by 940-cohort within-size target SD. These are sensitivity spans, not confidence or prediction intervals; iid resampling does not account for dependence and cannot generate unseen extremes.',
      'dependence_scenario':'First preselected graph at each size. H is closed-neighborhood indicator with rows normalized to unit Euclidean norm. Z=sqrt(1-rho)*epsilon+sqrt(rho)*H*eta with independent standard Gaussian vectors. rho=0,.35,.7. Standard normal margins exactly; transform Phi(Z) by standard Gumbel quantile. All original graph nodes retained. Exact production adaptive threshold and scalar map recomputed. Dependence strength is prescribed, not fitted; no physical spatial law, extremal index, or effective count is inferred. Compare scenario maximum expectation and scalar map errors with iid analytic expectation. MC standard errors reported.',
      'selection':'All settings fixed before runs. No threshold or model selected by these outcomes. Conditional moment invalidity retained; no fallback.',
      'limits':['Observed-input reconstructions include the target-attaining grain and are not surrogate predictions.',
        'One graph per size in copula scenarios; graph size and particular topology are not independently varied.',
        'Repeated Monte Carlo populations test assumed statistical models, not new physical microstructures.',
        'Conditional likelihood numerical boundary is retained and flagged; a near-exponential tail poorly identifies parent location.',
        'MCSE quantifies simulation noise only; fixed-prediction model training uncertainty is outside this study.']}
    pp=HERE/'protocol.json'
    if args.lane!='summarize':
        if pp.exists():
            old=json.loads(pp.read_text());assert old['seed']==seed and old['conditional_reps']==args.conditional_reps and old['observed_reps']==args.observed_reps and old['graph_reps']==args.graph_reps
        else:write_json(pp,protocol)
    write_json(HERE/'numerical_checks.json',numerical_checks())
    if args.lane in ['all','conditional']:conditional_simulation(args.conditional_reps,seed)
    if args.lane in ['all','observed']:observed_stability(args.observed_reps,seed+1)
    if args.lane in ['all','graph']:graph_dependence(args.graph_reps,seed+2)
    if args.lane in ['all','summarize']:
        cs=pd.read_csv(HERE/'conditional_simulation_summary.csv');obs=pd.read_csv(HERE/'observed_stability_summary.csv');dep=pd.read_csv(HERE/'graph_scenario_summary.csv')
        plots(cs,obs,dep)
        write_json(HERE/'completion.json',{'status':'complete','elapsed_seconds_this_invocation':time.perf_counter()-start,
            'conditional_cells':len(cs),'observed_size_case_cells':len(obs),'graph_scenarios':len(dep),
            'limits':protocol['limits'],'outputs':{p.name:sha(p) for p in HERE.glob('*') if p.is_file() and p.name not in ['completion.json']}})
    print('DONE',args.lane,'seconds',round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':main()
