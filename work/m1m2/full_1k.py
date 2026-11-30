"""Complete diagnostics on an already trained checkpoint without more updates."""
import argparse
from pathlib import Path

from train import evaluate,write

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group')
    p.add_argument('directory',type=Path)
    p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args()
    result=evaluate(a.directory/'model_01000.pt',a.group,True,a.jobs)
    write(a.directory/'eval_full_01000.json',result)
    print(a.group,result['summary']['outcomes'],flush=True)

