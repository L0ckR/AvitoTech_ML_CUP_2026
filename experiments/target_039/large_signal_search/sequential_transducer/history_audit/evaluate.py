"""Frozen auxiliary-head comparison on a single independently drawn pre-show decision per buyer."""
import argparse
import hashlib
import json

import numpy as np
import torch

from ..data import ROOT, parts, vectors
from ..model import Ranker, inputs
from .count import HERE, load, masks


def choices(n_buyers,scope):
    rows=[]
    groups={}
    for k in parts('val'):
        history={name:load('val',k,name) for name in ('feed','uid','timestamp','hlen','hidx','hcat','htype','hsource')}
        groups[k]=history
        idx,h=history['hidx'],history['hlen']
        eligible=masks(idx,h)[-1]
        allowed=history['uid']>0
        if scope=='held':
            allowed &= history['timestamp']>1790110848
        for j in np.flatnonzero(allowed&eligible.any(1)):
            rows.append((int(history['timestamp'][j]),int(history['feed'][j]),int(history['uid'][j]),k,j))
    earliest={}
    for _,f,u,k,j in sorted(rows):
        earliest.setdefault(u,(f,k,j))
    rng=np.random.default_rng(1911331)
    sample=rng.choice(np.array(sorted(earliest)),size=n_buyers,replace=False)
    choices=[]
    for u in sample:
        f,k,j=earliest[u]; row=groups[k]
        allowed=masks(row['hidx'][j:j+1],row['hlen'][j:j+1])[-1][0]
        # Index 0 in the eligible mask is b=age0, actual a=age4 and query x=age5.
        x=int(rng.choice(np.flatnonzero(allowed)))+5
        choices.append((f,int(u),k,j,x))
    return groups,choices,len(earliest)


def raw_batch(rows,groups,bank):
    def field(key):return np.stack([groups[k][key][j] for _,_,k,j,_ in rows])
    ix=field('hidx')
    present,remap=np.unique(ix[ix>=0],return_inverse=True)
    local=np.full(ix.shape,-1,'i4'); local[ix>=0]=remap
    table=torch.from_numpy(np.asarray(bank[present]).copy())
    count=len(rows); h=field('hlen')
    raw={'hidx':torch.tensor(local),'hpad':torch.from_numpy(np.arange(ix.shape[1])[None,:]>=h[:,None]),
         'user':torch.zeros(count,128,dtype=torch.int8),'idx':torch.full((count,1),-1),
         'x':torch.zeros(count,1,5),'rank':torch.zeros(count,1,5),'cat':torch.zeros(count,1,dtype=torch.int8),
         'pad':torch.ones(count,1,dtype=torch.bool)}
    raw.update({fieldname:torch.from_numpy(field(fieldname)) for fieldname in ('hcat','htype','hsource')})
    return raw,table,ix


def summaries(scores,base,mask):
    s=scores[mask];c=base[mask]
    verdict=lambda a:(a>0).astype(float)+.5*(a==0)
    a,b=verdict(s),verdict(c)
    return dict(buyers=len(s),correct=int((s>0).sum()),wrong=int((s<0).sum()),ties=int((s==0).sum()),
                accuracy=float(a.mean()),mean_margin=float(s.mean()),win_vs_cos=int((a>b).sum()),
                loss_vs_cos=int((a<b).sum()),accuracy_delta_vs_cos=float((a-b).mean()))


@torch.inference_mode()
def main(cap,seed,stage,n_buyers,scope):
    if stage=='adapt' and scope!='held':
        raise ValueError('Adaptation must be assessed on chronologically held, distinct buyers.')
    torch.set_num_threads(2)
    root=ROOT/'weights'/str(cap)
    arms=['hstu','softmax','hstu_noaux']
    nets={}
    hashes={}
    for arm in arms:
        path=root/f'{arm}-{seed}-{stage}.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        model=Ranker(arm).eval()
        model.load_state_dict(state)
        nets[arm]=model;hashes[arm]=hashlib.sha256(path.read_bytes()).hexdigest()
    bank=vectors('val')
    groups,all_rows,support=choices(n_buyers,scope)
    results={k:[] for k in ['last_item_cosine',*arms]}
    bits={k:[] for k in ['same_category','all_three_same_category','neither_option_in_older_prefix']}
    errors={}; ages=[]
    for start in range(0,n_buyers,32):
        rows=all_rows[start:start+32]
        raw,table,ids=raw_batch(rows,groups,bank)
        rr=torch.arange(len(rows))
        age=torch.tensor([v[-1] for v in rows])
        # The dense head's query at q sees event x and previously recorded history.
        q=ids.shape[1]-1-age
        assert (age>=5).all()
        same=raw['hcat'][rr,age-1]==raw['hcat'][rr,age-5]
        bits['same_category'].extend(same.tolist())
        bits['all_three_same_category'].extend((same&(raw['hcat'][rr,age-1]==raw['hcat'][rr,age])).tolist())
        for i,cut in enumerate(age.tolist()):
            bits['neither_option_in_older_prefix'].append(not np.isin(ids[i,[cut-1,cut-5]],ids[i,cut:]).any())
        ages.extend(age.tolist())
        with torch.autocast('cpu',dtype=torch.bfloat16):
            d=inputs(raw,table)
            assert torch.equal(d['hidx'][rr,q+1],raw['hidx'][rr,age-1])
            assert torch.equal(d['hidx'][rr,q+5],raw['hidx'][rr,age-5])
            vv=table[raw['hidx'][rr[:,None],age[:,None]-torch.tensor([0,1,5])].long()].float()
            vv=torch.nn.functional.normalize(vv,dim=-1)
            results['last_item_cosine'].extend(((vv[:,0]*(vv[:,1]-vv[:,2])).sum(-1)).tolist())
            for name,model in nets.items():
                _,(past,future)=model(d,auxiliary=True)
                positive=(past[rr,q]*future[rr,q]).sum(-1)
                later=(past[rr,q]*future[rr,q+4]).sum(-1)
                results[name].extend((positive-later).tolist())
                if start==0:
                    changed={k:v.clone() for k,v in raw.items()}
                    new=torch.arange(ids.shape[1])[None,:]<age[:,None]
                    changed['user'][:]=101
                    changed['hidx'][new]=-1;changed['hpad'][new]=True
                    for k in ['htype','hcat','hsource']:
                        changed[k][new]=0
                    _,(z,_)=model(inputs(changed,table),auxiliary=True)
                    err=float((z[rr,q]-past[rr,q]).abs().max())
                    assert err==0
                    errors[name]=err
    mask={'all':np.ones(n_buyers,bool),**{k:np.asarray(v) for k,v in bits.items()}}
    base=np.asarray(results['last_item_cosine'])
    out={'source_shards':cap,'seed':seed,'checkpoint_stage':stage,'roster_scope':scope,'weights_sha256':hashes,
         'model_sha256':hashlib.sha256((HERE.parent/'model.py').read_bytes()).hexdigest(),
         'eligible_known_val_buyers':support,'buyers':n_buyers,'pair_selection_sha256':hashlib.sha256(np.array(all_rows,dtype='<i8').tobytes()).hexdigest(),
         'newest_first_anchor_slot_quantiles':np.quantile(ages,[0,.25,.5,.75,1]).tolist(),
         'max_query_change_after_removing_all_future_and_altering_user':errors,
         'metrics':{part:{arm:summaries(np.asarray(score),base,selected) for arm,score in results.items()}
                    for part,selected in mask.items()}}
    suffix='-held' if scope=='held' else ''
    (HERE/f'next-{cap}-{seed}-{stage}{suffix}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:{arm:round(v['accuracy'],5) for arm,v in row.items()} for k,row in out['metrics'].items()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cap',type=int,required=True);parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--stage',default='source');parser.add_argument('--buyers',type=int,default=2000)
    parser.add_argument('--scope',choices=('source_excluded_buyers','held'),default='source_excluded_buyers')
    a=parser.parse_args();main(a.cap,a.seed,a.stage,a.buyers,a.scope)
