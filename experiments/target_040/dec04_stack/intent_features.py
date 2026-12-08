"""Build history-defined intent alternatives for each candidate and its slate."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import polars as pl
from .scores import C
from ..fdx_pilot import blend
from ..fdx_pilot.train import training_indices

PARENT=Path('/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_exposure')
OUT=PARENT.parent/'dec04_stack_intent'
K=4
EDGE=['centroid_cos','peak_cos','top3_cos','category_fraction','is_best_mode','relative_to_other_modes',
      'mean_over_slate','max_over_slate','first_match_age','inverse_distance']
GATES=['mass','recent_mass','contact_mass','source_occurrence','cluster_cohesion','user_alignment',
       'mean_slate_cos','best_slate_cos','log_distinct']


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def alternatives(cand,cc,hist,hcat,types,source,ages,he,user):
    m=len(cand); count=len(hist)
    edge=np.zeros((m,K,len(EDGE)),'f'); gate=np.zeros((K,len(GATES)),'f')
    active=np.zeros(K,dtype=bool)
    if not count: return edge,gate,active
    w=(1/(1+ages*.08)**.6).astype('f')
    # A query-dependent source of diversity. Weight anchors by recency and density.
    cent=unit((hist*w[:,None]).sum(0))
    density=np.maximum(0,(hist@cent+.25))+.2
    n=min(K,count)
    centers=np.zeros((n,128),'f');seen=np.zeros(count,bool)
    best=np.full(count,-1.,'f')
    for j in range(n):
        seed=np.argmax(np.where(seen,-1.,np.maximum(1-best,0)**1.5*np.sqrt(w)*density))
        centers[j]=hist[seed];seen[seed]=True
        best=np.maximum(best,hist@centers[j])
    for _ in range(3):
        assigned=(hist@centers.T).argmax(1)
        for j in range(n):
            sel=assigned==j
            if sel.any():centers[j]=unit((hist[sel]*w[sel,None]).sum(0))
    assigned=(hist@centers.T).argmax(1)
    dots=cand@hist.T; center_cos=cand@centers.T
    for j in range(n):
        keep=np.flatnonzero(assigned==j)
        if not len(keep):continue
        active[j]=True
        sim=dots[:,keep]
        edge[:,j,0]=center_cos[:,j]
        edge[:,j,1]=sim.max(1)
        k=min(3,len(keep));edge[:,j,2]=np.partition(sim,-k,axis=1)[:,-k:].mean(1)
        edge[:,j,3]=(cc[:,None]==hcat[keep]).mean(1)
        edge[:,j,6]=center_cos[:,j].mean()
        edge[:,j,7]=center_cos[:,j].max()
        edge[:,j,8]=np.log1p(ages[keep[sim.argmax(1)]])/5
        edge[:,j,9]=np.sqrt(np.maximum(0,2-2*edge[:,j,1]))
        gate[j]=[len(keep)/count,w[keep].sum()/w.sum(),np.mean(types[keep]>=3),
                 np.mean(source[keep]==1),(hist[keep]@centers[j]).mean(),
                 user@centers[j],center_cos[:,j].mean(),center_cos[:,j].max(),
                 np.log1p(len(np.unique(he[keep])))/6]
    active_ids=np.flatnonzero(active)
    if len(active_ids):
        peak=edge[:,active_ids,0].max(1)
        edge[:,:,4]=(edge[:,:,0]>=peak[:,None]-1e-6)&active
        edge[:,:,5]=edge[:,:,0]-peak[:,None]
    return edge,gate,active


def build(split):
    roster=np.load(PARENT/split/'roster.npz'); ids=roster['ids'];starts=roster['starts']
    d=blend.FLAT/split;table=pl.read_parquet(d/'feeds.parquet')
    if split=='train':
        allowed=training_indices(len(table),630242,20261202)[:630241]
        assert len(np.unique(ids))==len(ids) and np.isin(ids,allowed).all()
    data={name:np.load(d/f'{name}.npy',mmap_mode='r') for name in ['cand_emb_idx','hist_emb_idx','cand_category_id',
        'hist_category_id','hist_item_id','hist_event_type','hist_event_source','user_emb']}
    bankpath=blend.TEMPLATE.parent/split/'item_embeddings'
    bank=np.memmap(bankpath/'data.memmap',mode='r',dtype='i1',shape=tuple(json.loads((bankpath/'data.meta').read_text())['shape']))
    dest=OUT/split;dest.mkdir(exist_ok=True,parents=True)
    ed=np.lib.format.open_memmap(dest/'edge.work.npy',mode='w+',dtype='f2',shape=(int(starts[-1]),K,len(EDGE)))
    gate=np.zeros((len(ids),K,len(GATES)),'f2'); active=np.zeros((len(ids),K),'?')
    for j,(f,co,m,ho,h) in enumerate(table[ids].select('fidx','cand_off','M','hist_off','H').iter_rows()):
        sl=slice(co,co+m);sh=slice(ho,ho+h)
        ci=data['cand_emb_idx'][sl];hi=data['hist_emb_idx'][sh];valid=hi>=0; cc=data['cand_category_id'][sl]
        cand=unit(bank[np.maximum(ci,0)].astype('f'));cand[ci<0]=0
        hist=unit(bank[hi[valid]].astype('f')); age=np.flatnonzero(valid)
        out,gt,ac=alternatives(cand,cc,hist,data['hist_category_id'][sh][valid],data['hist_event_type'][sh][valid],
              data['hist_event_source'][sh][valid],age,data['hist_item_id'][sh][valid],unit(data['user_emb'][f].astype('f')))
        ed[starts[j]:starts[j+1]]=out;gate[j]=gt;active[j]=ac
        if j and j%15000==0:print(split,j,flush=True)
    ed.flush(); del ed
    (dest/'edge.work.npy').replace(dest/'edge.npy')
    np.savez(dest/'mode.npz',gates=gate,active=active)
    receipt=dict(feeds=len(ids),rows=int(starts[-1]),roster_sha256=hashlib.sha256(ids.astype('<i8')).hexdigest(),
                 edge=EDGE,gate=GATES,scope='shared 20% cohort; train uses its uniform/adapted 63845-feed sample')
    (dest/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(split,receipt['feeds'],receipt['rows'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('splits',nargs='+');a=p.parse_args()
    for split in a.splits: build(split)
