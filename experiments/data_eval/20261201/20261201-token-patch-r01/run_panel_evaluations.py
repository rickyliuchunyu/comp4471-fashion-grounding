"""Run pre-registered eval only once each atomic input/selection is ready."""
import subprocess,sys,time,os
from pathlib import Path
p=Path(__file__).resolve().parent;pending=[(s,d) for s in (42,43,44) for d in ('gt','mhp','s0','fp')]
start=time.monotonic()
while pending:
    done=False
    for s,d in list(pending):
        suffix='' if s==42 else f'-seed{s}';file=p/f'choices-{d}{suffix}.json'
        if file.exists() and (p/f'eval-{d}{suffix}.json').exists():pending.remove((s,d));continue
        stage={'gt':'challenge','s0':'fp','mhp':'mhp','fp':'fp'}[d]
        if not (p/f'seed-{s}/selection.json').exists() or not (p/f'v-{stage}.npz').exists():continue
        subprocess.run([sys.executable,str(p/'evaluate_panels.py'),'--subset',d,'--seed',str(s)],check=True)
        pending.remove((s,d));done=True
    if pending and not done:
        if time.monotonic()-start>1200:raise RuntimeError(pending)
        time.sleep(3)
