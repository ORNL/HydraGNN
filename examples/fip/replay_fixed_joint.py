"""Replay deposited fixed-joint weights without fitting or changing source data."""
import argparse,copy,json,sys
from pathlib import Path
import numpy as np
import torch
import fixed_joint as s
import fixed_joint_outputs as e
from fixed_residual import FrozenResidualHead

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeat',type=int,choices=(0,1),required=True)
    p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--arm',choices=('G','E','E0','L','A','P','GM'),default='G')
    p.add_argument('--candidate',choices=('best_joint','best_maximum','final'),default='best_joint')
    p.add_argument('--subset',choices=('stopping','evaluation'),default='evaluation')
    p.add_argument('--residual',choices=('bulk_control','critical_treatment'))
    p.add_argument('--limit',type=int,help='Optional positive number of SVEs for a forward check')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.limit is not None and args.limit<1:p.error('--limit must be positive')
    if args.residual and (args.arm!='G' or args.candidate!='best_joint'):
        p.error('The deposited residual heads require G/best_joint')
    args.out.mkdir(parents=True,exist_ok=False)
    s.configure_runtime(args.out)
    try:
        inp=s.read_inputs(args.repeat,args.fold)
        inp['part']=copy.deepcopy(inp['part'])
        if args.limit: inp['part'][args.subset]=inp['part'][args.subset][:args.limit]
        key=f'repeat{args.repeat}_fold{args.fold}'
        base = f"final_models/fixed_joint/{key}/{args.arm}"
        selection = json.loads(s.data_path(f"{base}/selection.json").read_text())
        path = s.data_path(f"{base}/{args.candidate}.pt")
        assert s.sha(path)==selection['candidates'][args.candidate]['sha256']
        model,_=s.construct(inp,args.arm,torch.device('cpu'))
        state=torch.load(path,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model_state_dict'],strict=True)
        model.eval().requires_grad_(False)
        features=[]
        def capture(_module,values,kw):features.append((kw['x'] if 'x' in kw else values[0]).detach().cpu())
        hook=model.heads_NN[0]['branch-0'].register_forward_pre_hook(capture,with_kwargs=True)
        try: result=e.infer(model,inp,args.subset)
        finally:hook.remove()
        report=dict(arm=args.arm,candidate=args.candidate,repeat=args.repeat,fold=args.fold,
                    strict_load=True,checkpoint_sha256=s.sha(path),training=False,
                    n_sves=len(result['dataset_idx']),n_grains=len(result['pred_peak']))
        if args.candidate=='best_joint':
            canonical = e.load_npz(s.data_path(f"{base}/endpoints/{args.subset}.npz"))
            positions=np.asarray([np.flatnonzero(canonical['dataset_idx']==i)[0] for i in result['dataset_idx']])
            peaks=np.concatenate([canonical['pred_peak'][canonical['offsets'][i]:canonical['offsets'][i+1]] for i in positions])
            buckets=result['size_bucket'];nb=np.repeat(buckets,result['grain_count'])
            peak_error=np.max(np.abs(peaks-result['pred_peak'])/inp['stat']['grain_case_sd'])
            direct_error=np.max(np.abs(canonical['direct_prediction'][positions]-result['direct_prediction'])/inp['stat']['sd_by_size'][buckets])
            assert peak_error<1e-4 and direct_error<1e-4,(peak_error,direct_error)
            assert Path(inp["ds"].pt_path).resolve() == s.data_path("examples/cpfem_fip_data/outputs/full_data_v5.pt")
            report.update(peak_max_error_fitting_sd=float(peak_error),direct_max_error_fitting_sd=float(direct_error),raw_data_loaded_from_configured_location=True)
            fits = json.loads(s.data_path(f"{base}/endpoints/calibration.json").read_text())["fits"]
            calibrated=result['fitting_maximum_mean'][buckets].copy()
            canonical_bridge=canonical['fitting_maximum_mean'][buckets].copy()
            for c,fit in enumerate(fits):
                valid=result['bridge_eligible'][:,c]
                calibrated[valid,c]=fit['intercept']+fit['coefficient']*((result['raw_eligible_bridge'][valid,c]-fit['center'])/fit['scale'])
                valid=canonical['bridge_eligible'][positions,c]
                canonical_bridge[valid,c]=fit['intercept']+fit['coefficient']*((canonical['raw_eligible_bridge'][positions[valid],c]-fit['center'])/fit['scale'])
            result['cpu_calibrated_bridge']=calibrated
            result['canonical_calibrated_bridge']=canonical_bridge
            result['canonical_pred_peak']=peaks
            # The recorded arrays remain the reference for discontinuous tail membership.
            report['selected_count_differences']=int(np.count_nonzero(result['selected_count']!=canonical['selected_count'][positions]))
            if args.residual:
                directory = f"final_models/residual/{args.residual}/{key}"
                seal = json.loads(s.data_path(f"{directory}/selection.json").read_text())
                hp = s.data_path(f"{directory}/best.pt")
                assert s.sha(hp)==seal['selected_head_sha256']
                hstate=torch.load(hp,map_location='cpu',weights_only=False)['model_state_dict']
                head=FrozenResidualHead(hstate['grain_variance'],hstate['maximum_variance'],hstate['size_weights'],2026111700+10*args.repeat+args.fold)
                head.load_state_dict(hstate,strict=True);head.eval().requires_grad_(False)
                with torch.no_grad():
                    corrected=head(torch.cat(features),torch.from_numpy(peaks.copy()),torch.as_tensor(nb,dtype=torch.long)).numpy()
                residual_reference = e.load_npz(s.data_path(f"{directory}/{args.subset}.npz"))
                pos=[np.flatnonzero(residual_reference['dataset_idx']==i)[0] for i in result['dataset_idx']]
                expected=np.concatenate([residual_reference['new_raw_grain_prediction'][residual_reference['offsets'][i]:residual_reference['offsets'][i+1]] for i in pos])
                err=np.max(np.abs(corrected-expected)/np.sqrt(hstate['grain_variance'].numpy()[nb]))
                assert err<1e-4,err
                result['residual_pred_peak']=corrected
                report.update(residual=args.residual,residual_sha256=s.sha(hp),residual_max_error_fitting_sd=float(err))
        np.savez_compressed(args.out/'predictions.npz',**result)
        (args.out/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()

if __name__=='__main__':main()
