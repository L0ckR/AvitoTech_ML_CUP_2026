"""Queue an isolated packed v9 seed behind existing GPU experiments; continue from early-calibration gates."""
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from . import evaluate,worker as w
from .. import full_epochs as prior
from ... import evaluate as ev,seed_pool
from ...gpu_queue import lease
from ...loss_weighting import capture


def status(phase,**fields):
    ev.write_report(w.JOB/'queue-status.json',dict(pid=os.getpid(),phase=phase,time=time.time(),
                    protocol_sha=ev.sha(w.HERE/'protocol.md'),**fields))


def prerequisites():
    pilot=prior.HERE/'gpu-512.json'
    paired=capture.HERE/'finished.json'
    status('waiting_for_prior_jobs',v9_23_first_epoch=str(pilot),paired_check=str(paired))
    print('Waiting for verified seed23/512 and both prior loss-weighting arms; GPU available to existing jobs.',flush=True)
    while not(pilot.exists() and paired.exists()):
        time.sleep(20)
    receipt=w.read(paired)
    if set(receipt)!={'42','666'}:raise ValueError('Missing prior paired arm')
    for key in receipt:
        folder=capture.WORK/f'branch-{key}'
        if receipt[key]['index']!=capture.END or receipt[key]['weights_sha']!=ev.sha(folder/'resume.pt'):
            raise ValueError('Unexpected prior loss-weighting checkpoint')
    native_plan=prior.expected()
    prior.published_pilot(512,*native_plan)


def current():
    path=w.JOB/'resume.pt'
    if not path.exists():return 0
    state=w.load(path)
    if state['recipe']['seed']!=w.SEED or state['recipe']['pack_width']!=w.WIDTH:
        raise ValueError('Different existing optimizer state in independent job')
    return int(state['index'])


def train_until(end):
    while current()<end:
        start=current()
        stop=min(end,start+32)
        status('waiting_for_training_gpu',completed=start,target=stop)
        with lease('cuda'):
            status('training',completed=start,target=stop)
            subprocess.run(['bash',str(w.HERE/'run_local.sh'),'worker','--stop',str(stop)],check=True)
        if current()!=stop:raise ValueError('Packed seed stopped away from its requested boundary')
    # A controller can be interrupted after authoritative resume and before the derived checkpoint.
    if not (w.JOB/f'{end}.pt').is_file():
        with w.lock(w.JOB/'training.lock'):
            state=w.load(w.JOB/'resume.pt')
            if state['index']!=end:raise ValueError('Missing already-passed historical milestone')
            w.boundary_derived(w.JOB,state)


def forecast(end):
    receipt=w.JOB/f'{end}-val.json'
    if not receipt.exists():
        status('waiting_for_validation_gpu',target=end)
        with lease('cuda'):
            status('validating',target=end)
            subprocess.run(['bash',str(prior.HERE/'run_local.sh'),'predict','--name',w.NAME,'--at',str(end),
                '--device','cuda','--threads','2','--micro-feeds','128','--micro-slots','14000','--cuda-memory-gib','10',
                '--split','val'],check=True)
    if w.read(receipt)['ckpt_sha']!=ev.sha(w.JOB/f'{end}.pt'):
        raise ValueError('Registered native forecast has different weights')
    evaluate.publish(w.JOB,end)


def calibration(end):
    keys,off=seed_pool.canonical('val')
    scores=[];sha={}
    for name,job in (('seed23',prior.JOB),('seed61',w.JOB)):
        values,note,_=evaluate.verified_native(job,end,keys,smoke=name=='seed23')
        scores.append(ev.standardized(values,off));sha[name]=note['pred_sha']
    with np.load(ev.DATA) as src:
        if ev.sha(ev.DATA)!=ev.DATA_SHA or int(src['cal'].sum())!=2524:
            raise ValueError('Unexpected one-day calibration cohort')
        use=np.repeat(src['cal'],np.diff(off))
        f,i,y=(src[k][use] for k in ('f','i','y'))
    base,second=scores
    judge=ev.official_scorer()
    m0=ev.assess(base[use],f,i,y,judge)
    m1=ev.assess(((base[use]+second[use])*.5),f,i,y,judge)
    delta=ev.compare(m1,m0,y)['delta']
    result=dict(end=end,calibration_feeds=2524,seed23=m0['summary']['ndcg'],equal_pool=m1['summary']['ndcg'],
                delta=delta,continue_training=bool(delta>0),validation_input_sha=ev.DATA_SHA,forecasts=sha,
                protocol_sha=ev.sha(w.HERE/'protocol.md'))
    path=w.HERE/f'continuation-{end}.json'
    if path.exists() and result!=w.read(path):raise ValueError('Prior calibration determination changed')
    ev.write_report(path,result)
    return result


def run():
    torch.set_num_threads(1)
    w.JOB.mkdir(exist_ok=True,parents=True)
    with w.lock(w.JOB/'queue.lock'):
        try:
            if not torch.cuda.is_available():raise RuntimeError('Registered launcher requires CUDA visibility')
            audit=w.read(w.HERE/'audit.json')
            if audit['protocol_sha']!=ev.sha(w.HERE/'protocol.md') or not audit['replayed_model_and_adamw_bitwise']:
                raise ValueError('Missing registered CPU replay audit')
            prerequisites()
            for end in (128,512,1024,2560,5120):
                train_until(end);forecast(end)
                if end in (128,512):
                    result=calibration(end)
                    if not result['continue_training']:
                        status('stopped_by_registered_calibration',index=end,result=result)
                        return
            state=w.load(w.JOB/'resume.pt')
            recipe,plan,steps,feeds,rows,_=w.specification()
            m,opt=w.make_model('cpu')
            index,step,_=w.restore(state,recipe,plan,steps,feeds,rows,m,opt)
            if index!=5120 or step!=recipe['total_steps']:raise ValueError('Full horizon incomplete')
            status('complete',index=index,steps=step,weights_sha=ev.sha(w.JOB/'5120.pt'))
        except BaseException as exc:
            status('interrupted',error=f'{type(exc).__name__}: {exc}')
            raise


if __name__=='__main__':run()
