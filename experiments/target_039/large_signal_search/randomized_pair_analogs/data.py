"""Build label-blind, disjoint hard comparisons across the entire Public ranking."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment
from experiments.neural_fulltrain_20261117.compare import digest
from ..positive_observability.browsing_passes.next_choice.data import ARCHIVE
from ..sequential_transducer.data import Shard,parts
from ..input_information.sequence_negatives.assess import hash64


HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-randomized-pair-analogs')
HIDDEN=(Path('/tmp/avito-cross-seed-latents-039/seed42-hidden.npy'),Path('/tmp/avito-observation-neural-039/validation.npy'))
KEYFILE=(HIDDEN[0].with_name('seed42-keys.parquet'),HIDDEN[1].with_name('validation.parquet'))
PROD=Path('solution/history-neural-fulltrain-r02')
KEYS=['feed_id','item_id']


def write(k,obj):(HERE/(k+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')


def states(f,i):
    history=[json.loads(HIDDEN[0].with_name('seed42-manifest.json').read_text()),json.loads(HIDDEN[1].with_name('manifest.json').read_text())]
    assert digest(PROD/'seed-42'/'pretrained.pt')==history[0]['checkpoint_sha256']
    assert digest(PROD/'seed-666'/'pretrained.pt')==history[1]['anchor_sha256']
    group=np.lib.format.open_memmap(WORK/'states.npy',mode='w+',shape=(len(i),256),dtype='f4')
    for j,(kp,sp) in enumerate(zip(KEYFILE,HIDDEN)):
        raw=pl.read_parquet(kp,columns=KEYS).with_row_index('raw').sort(KEYS)
        np.testing.assert_array_equal(raw['feed_id'],f);np.testing.assert_array_equal(raw['item_id'],i)
        s=np.load(sp,mmap_mode='r');assert s.shape==(len(f),128)
        ix=raw['raw'].to_numpy()
        for a in range(0,len(f),8192):
            r=slice(a,a+8192);v=np.array(s[ix[r]],copy=True)
            group[r,j*128:(j+1)*128]=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-7)
    group.flush()
    return group


def main():
    WORK.mkdir(exist_ok=True);d=np.load(ARCHIVE);f,i,b,off=[d[k] for k in ('f','i','b','off')]
    v=states(f,i);keys=f[off[:-1]];uid=np.full(len(keys),-1,'i4');category=np.full(len(f),-1,'i2')
    for part in parts('val'):
        sh=Shard('val',part);j=np.searchsorted(keys,sh.feed);np.testing.assert_array_equal(keys[j],sh.feed);uid[j]=sh.uid
        for g,q in enumerate(j):
            s=slice(sh.offset[g],sh.offset[g+1]);order=np.argsort(sh.iid[s],kind='stable');r=slice(off[q],off[q+1])
            np.testing.assert_array_equal(sh.iid[s][order],i[r]);category[r]=sh.cat[s][order]
    l=[];r=[];gid=[];rank=[];width=[];size=np.diff(off)
    for g,(a,b0) in enumerate(zip(off[:-1],off[1:])):
        ordered=np.lexsort((i[a:b0],-b[a:b0]))+a; n=b0-a
        for start in range(0,n,8):
            block=ordered[start:start+8];half=len(block)//2
            if not half:continue
            x,y=block[:half],block[half:]
            sim=v[x]@v[y].T*.5 + .15*(category[x,None]==category[y][None,:])
            # Lexicographic tie breaking by canonical Public order in the Hungarian algorithm.
            ii,jj=linear_sum_assignment(-sim)
            l.extend(x[ii]);r.extend(y[jj]);gid.extend([g]*half);rank.extend(start+ii+1);width.extend(half+jj-ii)
    L,R,G,A,delta=[np.asarray(k,'i4') for k in (l,r,gid,rank,width)]
    assert np.all(b[L]>=b[R]) and len(np.unique(np.concatenate((L,R))))==2*len(L)
    fold=(hash64(np.where(uid>0,uid.astype('i8'),-(keys.astype('i8')+1)).astype('u8')+137771)%5).astype('i1')
    pair_bucket=(np.digitize(A,(5,21,61))*6+np.digitize(size[G],(51,120))*2+(category[L]==category[R])).astype('i1')
    # Supervised donors are known, nonheld users. Anonymous target queries may retrieve strictly known other people only.
    external=np.unique(uid[(d['cal']|d['early']|d['late'])&(uid>0)])
    eligible=d['fit']&(uid>0)&~np.isin(uid,external)
    np.savez(WORK/'pairs.npz',left=L,right=R,g=G,rank=A,gap=delta,bucket=pair_bucket,fold=fold,
             uid=uid,category=category,eligible=eligible)
    y=d['y'];discord=y[L]!=y[R]
    stats={}
    for p in ('fit','cal','early','late'):
        m=d[p][G];s=m&discord
        stats[p]=dict(menus=int(d[p].sum()),pairs=int(m.sum()),paired_rows=int(2*m.sum()),rows=int(size[d[p]].sum()),
             discordant=int(s.sum()),BASE_wins=int(y[L[s]].sum()),distinct_known_discordant_buyers=len(np.unique(uid[G[s]][uid[G[s]]>0])),
             median_rank_separation=float(np.median(delta[m])),same_category=int((m&(category[L]==category[R])).sum()))
    write('design',dict(phases=stats,eligible_fit_menus=int(eligible.sum()),known_outer_excluded_from_fit=int((d['fit']&np.isin(uid,external)).sum()),
                        supervised_donor_pairs=int((eligible[G]&discord).sum()),frozen_checkpoints=['seed-42/pretrained.pt','seed-666/pretrained.pt']))
    print(stats,flush=True)
if __name__=='__main__':main()
