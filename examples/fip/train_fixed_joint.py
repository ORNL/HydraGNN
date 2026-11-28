"""Train a new fixed-120-epoch model in a fresh output folder."""
import argparse,json,os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import numpy as np
import torch
import fixed_joint as s

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeat',type=int,choices=(0,1),required=True)
    p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--arm',choices=('G','E','E0','L','A','P','GM'),default='G')
    p.add_argument('--device',default='cpu');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);s.configure_runtime(a.out)
    try:
        inp=s.read_inputs(a.repeat,a.fold);model,meta=s.construct(inp,a.arm,torch.device(a.device))
        optimizer=s.optimizer_for(model);s.seed_training(inp['part']);history=[];best=float('inf')
        for epoch in range(s.EPOCHS):
            total=np.zeros(3);count=0
            for batch in s.loader(inp['values'][:inp['n']],inp['stat']['permutations'][epoch].tolist()):
                batch=batch.to(a.device);total+=s.step(model,optimizer,batch)*batch.num_graphs;count+=batch.num_graphs
            assert count==inp['n'];score=s.stopping(model,inp)
            row=dict(epoch=epoch,fitting_joint_loss=float(total[0]/count),stopping_joint_loss=score['joint_loss'],learning_rate=s.LR)
            history.append(row)
            if score['joint_loss']<best:
                best=score['joint_loss'];torch.save(dict(model_state_dict=model.state_dict(),epoch=epoch,stopping_joint_loss=best),a.out/'best_joint.pt')
            (a.out/'history.json').write_text(json.dumps(history,indent=2)+'\n');print(json.dumps(row),flush=True)
        (a.out/'recipe.json').write_text(json.dumps(dict(repeat=a.repeat,fold=a.fold,arm=a.arm,epochs=s.EPOCHS,learning_rate=s.LR,weight_decay=s.WD,batch_size=s.BATCH,selection='minimum combined stopping loss'),indent=2)+'\n')
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()

if __name__=='__main__':main()
