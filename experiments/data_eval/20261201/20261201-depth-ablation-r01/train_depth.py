"""Replay the archived fit protocol. Only candidate-transformer depth varies."""
import sys,json,os
from pathlib import Path
out=Path(__file__).resolve().parent
archive=out.parent/'20261120-ranker-architecture-r01'
sys.path[:0]=[str(archive/'source'/'src'),str(archive/'source')]
from depth_models import build_model,STABLE
import torch
import experiment as ex

def main(seed):
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    for depth in (1,3):
        ex.ROOT=out/f'depth-{depth}'
        ex.models={'supervised':lambda dimension:build_model(depth,dimension)}
        dest=ex.ROOT/f'seed-{seed}'
        if (dest/'selected.pt').exists():
            print('completed',depth,seed,flush=True); continue
        ex.train(seed)
        olddir=STABLE/f'seed-{seed}'/'supervised'
        archived=ex.read(olddir/'selection.json')
        report=ex.read(dest/'supervised/selection.json')
        for k in ['order_hash','fit_file_sha','tuning_file_sha']:assert report[k]==archived[k],k
        if depth==1:
            a=torch.load(olddir/'selected.pt',map_location='cpu')
            b=torch.load(dest/'supervised/selected.pt',map_location='cpu')
            assert a['model'].keys()==b['model'].keys()
            diff=max((a['model'][k]-b['model'][k]).abs().max().item() for k in a['model'])
            report['max_abs_weight_difference_vs_archived']=diff
            report['same_checkpoint_update_as_archive']=report['selected']['step']==archived['selected']['step']
        report.update(depth=depth, seed=seed, width=64, heads=4, ffn=128, updates=490)
        ex.write(dest/'selection.json',report)
        os.link(dest/'supervised/selected.pt',dest/'selected.pt')
        print('ready',depth,seed,report['parameters'],report['selected'],flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
