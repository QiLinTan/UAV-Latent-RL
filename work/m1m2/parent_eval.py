"""Apply the frozen parent to the same scripted handoff challenges."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path
import sys

from common import PARENT
from evaluate import init_eval,sample_challenge


def main(target):
    cases = [(name,i) for name in ('front','side','narrow','turns') for i in range(3)]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context('spawn'),
                             initializer=init_eval,initargs=('E0',str(PARENT))) as pool:
        rows = list(pool.map(sample_challenge,cases))
    target.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))

