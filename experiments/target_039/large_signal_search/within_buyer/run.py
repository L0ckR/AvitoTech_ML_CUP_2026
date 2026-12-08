"""Estimate a within-person change in listing utility between two observed historical contexts."""
import argparse
import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from ..organic_choices.run import train,table_and_remap,CHOICE,RAW_VAL,OrganicMatcher
from .data import WORK,HERE


def score(models,device,path,data_root,output):
    with np.load(path) as raw:
        d={k:raw[k] for k in ('hist_idx','hcat','htype','hsource','cand_idx','cat','offset','item','feed')}
        if 'target' in raw: d['target']=raw['target']
    vectors,(qidx,hidx)=table_and_remap(data_root,d['cand_idx'],d['hist_idx'])
    off=d['offset'];length=np.diff(off); order=np.argsort(length)
    out={k:np.empty(len(qidx),np.float32) for k in ['real','shuffled','raw','recent_real','recent_raw']}
    both=(d['hcat'][:,:16]>=0).sum(1)>=8
    both &= (d['hcat'][:,16:32]>=0).sum(1)>=8
    with torch.inference_mode():
        for j in range(0,len(order),32):
            rows=order[j:j+32]; pos=np.arange(length[rows].max()); active=pos<length[rows,None]
            ix=np.where(active,off[rows,None]+pos,0)
            q=vectors[torch.as_tensor(qidx[ix]).long()].to(device)
            cat=torch.as_tensor(d['cat'][ix],device=device).long()
            arms=[]
            for window in (slice(0,16),slice(16,32)):
                hv=vectors[torch.as_tensor(hidx[rows,window]).long()].to(device)
                hc,ht,hs=(torch.as_tensor(d[k][rows,window],device=device).long() for k in ('hcat','htype','hsource'))
                mask=hc>=0; ctx=hv,hc.clamp_min(0),ht.clamp_min(0),hs.clamp_min(0),mask
                sim=F.normalize(q.float(),dim=-1)@F.normalize(hv.float(),dim=-1).transpose(1,2)
                scores={'raw':4*sim.masked_fill(~mask[:,None,:],-1.).amax(-1)}
                scores.update({k:m(m.history(*ctx),q,cat) for k,m in models.items()})
                arms.append({k:s.cpu().numpy() for k,s in scores.items()})
            for k,s in arms[0].items():
                out[k][ix[active]]=((s-arms[1][k])*both[rows,None])[active]
            for k in ('real','raw'): out['recent_'+k][ix[active]]=arms[0][k][active]
    assert all(np.isfinite(s).all() for s in out.values())
    vals=dict(feed_id=np.repeat(d['feed'],length),item_id=d['item'])
    if 'target' in d: vals['target']=d['target']
    pl.DataFrame(dict(**vals,**out)).write_parquet(output)
    print('Scored',len(qidx),'rows, with two supported windows for',int(both.sum()),'feeds',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--score-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.score_only:
        models={k:OrganicMatcher().to(device) for k in ('real','shuffled')}
        for k,m in models.items():
            m.load_state_dict(torch.load(WORK/f'matcher-{k}.pt',map_location=device,weights_only=True));m.eval()
    else:
        with np.load(WORK/'train.npz') as raw: data={k:raw[k] for k in raw.files}
        a,b=data['a'],data['b']
        assert np.array_equal(data['uid'][a],data['uid'][b]) and np.array_equal(data['cat'][a],data['cat'][b])
        assert np.all(data['depth'][b]>data['depth'][a])
        models=train(data,device,WORK,HERE)
    score(models,device,CHOICE/'val.npz',RAW_VAL,WORK/'scores.parquet')
