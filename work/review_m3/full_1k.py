"""Apply the full frozen benchmark to the saved M3 1k model."""
import argparse
from pathlib import Path
from train import evaluate,write

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args=p.parse_args()
    point=args.root/'model_01000.pt'
    output=args.root/'eval_full_01000.json'
    if output.exists():
        raise FileExistsError(output)
    value=evaluate(point,'E0',True,3)
    write(output,value)
    print(value['summary']['outcomes'],flush=True)

