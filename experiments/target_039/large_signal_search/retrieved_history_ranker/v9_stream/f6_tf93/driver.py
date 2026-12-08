"""Yield the local GPU between F6 groups and complete both independent and official evaluations."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
from time import sleep, time


HERE=Path(__file__).resolve().parent
ROOT=Path('/tmp/avito-retrieved-history-ranker')
JOB=ROOT/'v9-stream/f6-tf93'
COMMAND=HERE/'run_local.sh'
STAGES=(128,512,1024,2560,5120)


def status(phase,**other):
    p=JOB/'driver.json';tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),time=time(),**other),indent=2)+'\n');tmp.replace(p)


def current():
    p=JOB/'progress.json'
    if not p.exists():return 0
    card=json.loads(p.read_text()); n=card['index']
    if n%8 or card['step']<1 or not (JOB/'resume.pt').exists():raise ValueError('F6 resume or progress broken')
    return n


def command(args,controller,lease=None):
    handles=[controller.fileno()]
    if lease is not None:handles.append(lease.fileno())
    subprocess.run(['bash',str(COMMAND),*map(str,args)],pass_fds=tuple(handles),check=True)


def wait_cpu():
    # No-op if the independent CPU first group completed or exited before committing.
    with (JOB/'training.lock').open('a') as held:
        try:fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            status('cpu_training_first_eight_shards')
            fcntl.flock(held,fcntl.LOCK_EX)


def holdout(n,ctl):
    if not (HERE/f'holdout-f6_{n}.json').exists():
        status('independent_326_feeds',target=n)
        command(['holdout','--step',n],ctl)


def gpu(args,ctl,n):
    for attempt in range(2):
        status('waiting_for_local_gpu',action=args[0],target=n,attempt=attempt+1)
        try:
            with (ROOT/'ranking-gpu.lock').open('a') as lease:
                fcntl.flock(lease,fcntl.LOCK_EX)
                status('on_local_gpu',action=args[0],target=n,attempt=attempt+1)
                command(args,ctl,lease)
            return
        except subprocess.CalledProcessError:
            if attempt==1:raise
            sleep(15)


def run():
    JOB.mkdir(exist_ok=True)
    with (JOB/'controller.lock').open('a') as ctl:
        fcntl.flock(ctl,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            wait_cpu()
            for n in range(8,5121,8):
                if current()<n:
                    gpu(['worker','--stop',n,'--device','cuda'],ctl,n)
                    if current()!=n:raise ValueError('F6 worker returned without expected commit')
                if n==8 or n in STAGES:holdout(n,ctl)
                if n in STAGES and not (HERE/f'validation-{n}.json').exists():
                    gpu(['predict','--step',n,'--device','cuda'],ctl,n)
                elif n in STAGES:
                    record=json.loads((HERE/f'validation-{n}.json').read_text())
                    if record['eligible'] and not (HERE/f'release-{n}.json').exists():
                        gpu(['predict','--step',n,'--device','cuda'],ctl,n)
                if current()==n and n!=5120:sleep(6)
            status('complete',index=current())
        except Exception as exc:
            status('failed',index=current(),error=str(exc));raise


if __name__=='__main__':run()
