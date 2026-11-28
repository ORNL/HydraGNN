"""Independent threshold / heldout grain conditional Gumbel diagnostic.

Threshold computed on first random half; conditional likelihood and GOF on
exceedances from second half. Grain independence is an explicit assumption.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
CASES=['lcf_fs','lcf_wp','hcf_fs','hcf_wp'];SIZES=[125,177,250,354,500]
def cdf(y,t,b):
    return 1-(-np.expm1(-t*np.exp(-np.asarray(y)/b)))/(-np.expm1(-t))
def conditional_draw(n,t,b,rng):
    p=rng.random(n)
    # Survival ratio inversion. Exponential limit remains stable down to t=e^-12.
    return -b*np.log(-np.log1p(-(1-p)*(-np.expm1(-t)))/t)
def fit(y):
    m=float(np.mean(y));z=np.asarray(y)/m;n=len(z)
    def obj(q):
        logt,logb=q;t=np.exp(logt);b=np.exp(logb);v=z/b;e=np.exp(-v)
        logsf=np.log(-np.expm1(-t))
        ll=n*(logt-logb)-v.sum()-t*e.sum()-n*logsf
        ratio=t/np.expm1(t) if t<700 else 0.
        grad=np.array([n-t*e.sum()-n*ratio,-n+v.sum()-t*(v*e).sum()])
        return -ll,-grad
    # Same deterministic fitting procedure in every bootstrap replicate.
    answers=[minimize(obj,[-2,0],jac=True,method='L-BFGS-B',bounds=[(-12,8),(-4,4)],options={'maxiter':120,'ftol':1e-10}),minimize(obj,[1,0],jac=True,method='L-BFGS-B',bounds=[(-12,8),(-4,4)],options={'maxiter':120,'ftol':1e-10})]
    f=min(answers,key=lambda q:q.fun);t,b=np.exp(f.x);b*=m
    pit=np.sort(cdf(y,t,b));D=max(np.max(np.arange(1,n+1)/n-pit),np.max(pit-np.arange(n)/n))
    boundary=bool(f.x[0]<-11.99 or f.x[0]>7.99 or abs(f.x[1])>3.99)
    return {'t':float(t),'scale':float(b),'a':float(-f.x[0]),'D':float(D),'boundary':boundary,'exponential_limit_boundary':bool(f.x[0]<-11.99),'optimization_success':bool(f.success),'log_likelihood_scaled':float(-f.fun),'pit':pit}
def bh(p):
    p=np.asarray(p);o=np.argsort(p);q=np.empty(len(p));q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--bootstrap',type=int,default=199);args=ap.parse_args()
    start=time.perf_counter();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    spec=json.loads((out/'frozen_spec.json').read_text());chosen=spec['chosen_sve_ids'];arrays=np.load(args.input);groups={};buckets={}
    for part in ['train','val','test']:
        ids=arrays[part+'_dataset_idx'];ys=arrays[part+'_y'];bs=arrays[part+'_bucket']
        for i in chosen:
            ix=np.flatnonzero(ids==i)
            if len(ix):groups[i]=ys[ix];buckets[i]=int(bs[ix[0]])
    splitrows=[];data={};fits=[]
    for i in chosen:
        y=groups[i];N=len(y);perm=np.random.default_rng(20261005+i).permutation(N);first=perm[:N//2];second=perm[N//2:]
        for j,case in enumerate(CASES):
            v=y[first,j];u=float(v.mean()+v.std(ddof=1));w=y[second,j];tail=w[w>u]-u;k=len(tail)
            row={'sve_id':i,'case':case,'size_um':SIZES[buckets[i]],'N':N,'threshold_half_n':len(first),'assessment_half_n':len(second),'threshold':u,'selected_assessment_k':k,'under8':k<8,'under10':k<10,'bootstrap_requested':SIZES[buckets[i]]>=250 and k>=8}
            splitrows.append(row)
            if row['bootstrap_requested']:
                f=fit(tail);data[i,case]=(tail,f);fits.append({**row,**{q:r for q,r in f.items() if q!='pit'},'parent_loc':u-f['a']*f['scale']})
    pd.DataFrame(splitrows).to_csv(out/'independent_threshold_split_count_ledger.csv',index=False)
    rng=np.random.default_rng(20261006);rows=[]
    for index,row in enumerate(fits):
        y,f=data[row['sve_id'],row['case']];ge=failed=boundary=unsuccessful=0
        for rep in range(args.bootstrap):
            yy=conditional_draw(len(y),f['t'],f['scale'],rng)
            ff=fit(yy);boundary+=ff['boundary'];unsuccessful+=not ff['optimization_success']
            if np.isfinite(ff['D']):ge+=ff['D']>=f['D']
            else:failed+=1
        lo=(ge+1)/(args.bootstrap+1);hi=(ge+failed+1)/(args.bootstrap+1)
        rows.append({**row,'B':args.bootstrap,'bootstrap_p_lower':lo,'bootstrap_p_upper':hi,'MCSE':float(np.sqrt(hi*(1-hi)/(args.bootstrap+1))),'bootstrap_boundary_count':boundary,'bootstrap_optimizer_unsuccessful_count':unsuccessful,'bootstrap_nonfinite_count':failed,'null':'conditional_Gumbel_above_independent_fixed_u_with_near_exponential_closure','u_fixed_in_bootstrap':True})
        if (index+1)%8==0:print('TAILBOOT',index+1,'of',len(fits),'elapsed',round(time.perf_counter()-start,1),flush=True)
    df=pd.DataFrame(rows);df['BH_q_within_loading']=np.nan
    for loading in ['hcf','lcf']:
        ix=df.case.str.startswith(loading);df.loc[ix,'BH_q_within_loading']=bh(df.loc[ix,'bootstrap_p_upper'])
    df.to_csv(out/'independent_threshold_conditional_tail_bootstrap.csv',index=False)
    summary=[]
    for (size,case),d in df.groupby(['size_um','case']):
        summary.append({'size_um':size,'case':case,'n_sves':len(d),'k_min':int(d.selected_assessment_k.min()),'k_median':float(d.selected_assessment_k.median()),'k_max':int(d.selected_assessment_k.max()),'rejections_p05':int((d.bootstrap_p_upper<.05).sum()),'rejections_BH_q05':int((d.BH_q_within_loading<.05).sum()),'p_median':float(d.bootstrap_p_upper.median()),'D_median':float(d.D.median()),'observed_boundary_count':int(d.boundary.sum()),'observed_optimizer_unsuccessful_count':int((~d.optimization_success).sum()),'bootstrap_optimizer_unsuccessful_count':int(d.bootstrap_optimizer_unsuccessful_count.sum())})
    pd.DataFrame(summary).to_csv(out/'independent_threshold_summary_by_size_case.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42});colors=plt.get_cmap('viridis')([.35,.65,.9])
    for loading in ['hcf','lcf']:
        fig,axes=plt.subplots(2,2,figsize=(10.5,7.6),layout='constrained')
        for col,case in enumerate([loading+'_fs',loading+'_wp']):
            ax=axes[0,col]
            for b,size in enumerate([250,354,500]):
                d=df[(df.case==case)&(df.size_um==size)];ax.scatter(d.selected_assessment_k,d.bootstrap_p_upper,color=colors[b],s=35,label=str(size)+' μm')
                # Hollow rings denote the nonidentifiable exponential-limit parent.
                q=d[d.boundary];ax.scatter(q.selected_assessment_k,q.bootstrap_p_upper,s=75,facecolors='none',edgecolors='black',lw=.8)
            ax.axhline(.05,color='.3',ls='--',lw=1);ax.set_ylim(-.02,1.02);ax.set_xscale('log');ax.set_xlabel('Assessment-half exceedance count k');ax.set_ylabel('Refitted conditional bootstrap p');ax.set_title(case.upper().replace('_',' / '));ax.legend(frameon=False,fontsize=8)
            ax=axes[1,col]
            for b,size in enumerate([250,354,500]):
                ids=[i for i in chosen if SIZES[buckets[i]]==size];i=ids[len(ids)//2];y,f=data[i,case];k=len(y)
                ax.plot((np.arange(k)+.5)/k,f['pit'],marker='.',ms=3,color=colors[b],lw=1,label=str(size)+' μm, k='+str(k))
            ax.plot([0,1],[0,1],color='.3',ls='--',lw=1);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_xlabel('Empirical assessment-tail probability');ax.set_ylabel('Tail-fitted conditional Gumbel probability');ax.legend(frameon=False,fontsize=8)
        fig.suptitle(loading.upper()+': independent threshold, conditional tail fit\nFirst-half mean + SD selects second-half exceedances; rings mark parameter boundaries',fontsize=12)
        fig.savefig(out/(loading+'_independent_threshold_tail.pdf'));fig.savefig(out/(loading+'_independent_threshold_tail.png'),dpi=180);plt.close(fig)
    report={'status':'completed','elapsed_seconds':time.perf_counter()-start,'command':'python run_independent_threshold_tail.py --input '+args.input+' --output '+args.output+' --bootstrap '+str(args.bootstrap),'bootstrap_rows':len(df),'bootstrap_draws_per_row':args.bootstrap,'case_order':CASES,'summary':summary,'overall':{'reject_p05':int((df.bootstrap_p_upper<.05).sum()),'reject_BH_q05':int((df.BH_q_within_loading<.05).sum()),'observed_boundary':int(df.boundary.sum()),'observed_optimizer_unsuccessful':int((~df.optimization_success).sum()),'bootstrap_optimizer_unsuccessful':int(df.bootstrap_optimizer_unsuccessful_count.sum()),'bootstrap_nonfinite':int(df.bootstrap_nonfinite_count.sum())},'methods':[
      'Shared deterministic random grain split per SVE, seed20261005+SVEid. First half determines u=mean+sampleSD(ddof1); second half supplies independent-threshold exceedances, conditional on iid grains.',
      'Fit conditionalGumbel tail likelihood above fixedu. With y=x-u>0, t=exp(-(u-loc)/scale), logdensity=logt-logscale-y/scale-t*exp(-y/scale)-log(1-exp(-t)). Normalize y by its mean for fitting. Two deterministic optimization starts, analytic gradients, L-BFGS-B bounds logt[-12,8],logscaledscale[-4,4].',
      'Compute KS D against tail-fitted conditionalCDF. Bootstrap k conditionaldraws with u fixed independently; refit both parameters with same optimizer and recompute D. No ordinary fittedparameter KS pvalue. Plusone empirical p with'+str(args.bootstrap)+'draws.',
      'Report near-exponential boundary separately: as t approaches0 the conditionalGumbel tail approaches exponential, while parentlocation is weakly identified. Boundary CDF fits remain in bootstrap; do not interpret boundary parentlocation as a stable Gumbel estimate.',
      'All40representativeSVEs receive splitcount census. GOF restricted to250/354/500um rows with k>=8. BH adjustment within HCF and LCF across their48tests each.'
    ],'limitations':[
      'Random grain splitting does not remove physical spatial dependence. Independence between thresholdhalf and assessmenthalf is conditional on the iidgrain assumption; dependent grains require a spatial/block split and uncertainty study. BH interpretation assumes independence or suitable positive dependence across tests; linked case/SVE tests warrant caution.',
      'This is a diagnostic with a different independentlyestimated threshold, not a certification of the same-sample production mean+SD recipe. It isolates conditionaltail shape from fullpopulation bulk fit.',
      'Fewer than8exceedances are recorded as insufficientcount;125/177um rows are not bootstrap-tested. Nonrejection in smallsamples is not proof of Gumbel.',
      'Only one deterministic split per SVE and eightSVEs per large size.'+str(args.bootstrap)+'bootstrap draws give resolution'+str(1/(args.bootstrap+1))+' and appreciable MonteCarloerror near.05; more draws needed for borderline inference.',
      'The fittedconditional family includes a near-exponential numerical limit. Boundaries disclose weakparentidentification. Optimizerstatus/nonfinite bootstrap outputs are recorded without row deletion.',
      'No physicalplasticactivity, modelprediction improvement, voxelwithin-grain law, or across-SVE maxima law is established by this diagnostic.'
    ],'outputs':[str(p.resolve()) for p in out.glob('*independent_threshold*')]}
    (out/'independent_threshold_study_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['overall']),flush=True);print('DONE elapsed',report['elapsed_seconds'],flush=True)
if __name__=='__main__':main()
