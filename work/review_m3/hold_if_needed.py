"""Pause the exact active weak process if the full 1k fixed-map audit fails."""
import json
import os
from pathlib import Path
import signal
import sys
import time


root=Path(sys.argv[1])
full=root/'eval_full_01000.json'
if not full.exists():
    raise FileNotFoundError(full)
value=json.loads(full.read_text())['summary']
failure=value['success']<38 or value['severe']>0
if failure:
    matches=[]
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            argv=(process/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
        if len(argv)<8 or b'train.py' not in argv or b'../../outputs/review_m3/weak' not in argv:
            continue
        if b'--arm' in argv and argv[argv.index(b'--arm')+1]==b'weak':
            matches.append(int(process.name))
    if len(matches)>1:
        raise RuntimeError(f'expected at most one exact process, got {matches}')
    before=json.loads((root/'status.json').read_text())
    for pid in matches:
        try:
            os.kill(pid,signal.SIGINT)
        except ProcessLookupError:
            pass
    report=dict(evaluated_checkpoint=1000,success=value['success'],severe=value['severe'],
                last_status_before_hold=before,signal_sent=bool(matches),
                reason='fixed_full_1k_gate_failed')
    (root/'fixed_1k_hold.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
else:
    print('full 1k gate confirmed')

