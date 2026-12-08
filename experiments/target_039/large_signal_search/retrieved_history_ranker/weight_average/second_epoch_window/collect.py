"""Archive one prespecified 32-state interval of epoch two without modifying the active trainer."""
import fcntl
import json
from pathlib import Path
import time

import torch

from .. import stream, collect as first
from ...collab_input import continue_graph as graph
from ... import evaluate as ev

HERE=Path(__file__).resolve().parent
END=656
START=END-stream.WIDTH+1
WORK=first.WORK/'early-second-epoch'


def path(seed):
    return WORK/f'window-{seed}-{END}.pt'


def run():
    torch.set_num_threads(1);WORK.mkdir(exist_ok=True)
    with (WORK/'capture.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        models={seed:graph.load_source_graph(seed,128,'cpu')[0] for seed in first.SEEDS}
        schedule=graph.schedule()
        states={s:torch.load(path(s),map_location='cpu',weights_only=True) if path(s).exists() else None for s in first.SEEDS}
        while True:
            complete={}
            for seed,st in list(states.items()):
                next_index=START if st is None else st['index']+1
                if next_index>END:
                    complete[str(seed)]=ev.sha(path(seed));continue
                directory=graph.job_for(seed);progress=json.loads((directory/'progress.json').read_text())['index']
                if progress<next_index:continue
                state,digest=stream.read(directory/'resume.pt')
                st=stream.accumulate(st,state,digest,seed,END,models[seed],schedule)
                graph.save(path(seed),st);states[seed]=st
                if st['index']==START or st['index']==END: print('Captured',seed,st['index'],flush=True)
            if len(complete)==len(first.SEEDS):break
            time.sleep(.5)
        ev.write_report(HERE/'collection.json',dict(start=START,end=END,seeds=list(first.SEEDS),model_bundles=complete,
                    protocol_sha=ev.sha(HERE/'protocol.md'),updates={str(s):v['steps'] for s,v in states.items()}))


if __name__=='__main__':run()
