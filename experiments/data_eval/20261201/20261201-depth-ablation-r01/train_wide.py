import sys,os
from train_depth import ex,out,torch,STABLE
from wide_models import build_wide
seed=int(sys.argv[1])
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
ex.ROOT=out/'wide-3';ex.models={'supervised':build_wide}
ex.train(seed)
dest=ex.ROOT/f'seed-{seed}'
ref=ex.read(STABLE/f'seed-{seed}'/'supervised/selection.json')
report=ex.read(dest/'supervised/selection.json')
assert all(report[k]==ref[k] for k in ('order_hash','fit_file_sha','tuning_file_sha'))
report.update(depth=3,width=128,heads=8,ffn=256,seed=seed,updates=490);ex.write(dest/'selection.json',report)
os.link(dest/'supervised/selected.pt',dest/'selected.pt')
print('ready',seed,report['parameters'],report['selected'],flush=True)
