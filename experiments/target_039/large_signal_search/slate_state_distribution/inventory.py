"""Count directly witnessed first-next choices paired with actual co-displayed alternatives."""
import json
from pathlib import Path
import numpy as np

ROOT=Path('/tmp/avito-positive-observability')
TRANS=Path('/tmp/avito-sequential-transducer')
HERE=Path(__file__).resolve().parent


def load(folder,k):
    return np.load(folder/(k+'.npy'),mmap_mode='r')


def main():
    r=load(ROOT/'recovered-zeros','occurrences')
    with np.load(ROOT/'roster.npz') as a:
        start,look=a['starts'],a['look']
    hist=load(ROOT,'history-length')
    selected=[]
    indices=[]
    allbuyers=[]
    known=np.unique(np.concatenate([load(p.parent,'uid') for split in ['val','test'] for p in (TRANS/split).glob('*/uid.npy')]))
    for k in range(512):
        folder=f'{k:03d}';native=TRANS/'train'/folder;uid=load(native,'uid')
        allbuyers.append(uid[(uid>0)&~np.isin(uid,known)])
        a,b=np.searchsorted(r[:,0],(k,k+1))
        v=r[a:b];menu=v[:,1]
        ctx=load(ROOT/'anchor16'/folder,'context')
        use=(ctx[menu,4]-1==v[:,12])&(v[:,7]==1)&(v[:,3]>0)&~np.isin(v[:,3],known)
        z=v[use];m=z[:,1]
        if not len(m):continue
        hs=hist[look[start[k]+m]]
        off=load(native,'offset');cc=load(native,'cat');yy=load(native,'target')
        assert np.array_equal(z[:,3],uid[m]) and np.all(look[start[k]+m]>=0)
        ng=np.array([np.count_nonzero((cc[i:j]==c)&(yy[i:j]==0)) for i,j,c in zip(off[m],off[m+1],z[:,6])])
        indices.append((a+np.flatnonzero(use)).astype("i4"))
        selected.append(np.column_stack([z[:,3],z[:,4],z[:,16],z[:,15],z[:,11],hs,np.diff(off)[m],ng,ctx[m,4]]))
    q=np.concatenate(selected)
    assert len(np.unique(q[:,1]))==len(q)
    eligible=q[:,7]>=3
    passport=Path("/tmp/avito-slate-state-distribution");passport.mkdir(exist_ok=True)
    tmp=passport/"first-writing.npz"
    np.savez(tmp,index=np.concatenate(indices)[eligible],history_length=q[eligible,5],size=q[eligible,6],same_cat_zero=q[eligible,7],added_count=q[eligible,8])
    tmp.replace(passport/"first.npz")
    rows={}
    for split,filt in [('all',np.ones(len(q),bool)),('early',q[:,2]==1),('late_new',q[:,2]==2)]:
        for protocol,strict in [('full_overlap',q[:,3]==1),('anchor16',np.ones(len(q),bool))]:
            for gap,h in [('24h',86400),('any',2**31-1)]:
                mask=filt&strict&(q[:,4]<=h)&(q[:,7]>=3)
                v=q[mask]
                rows[f'{split}_{protocol}_{gap}']={
                    'menus':len(v),'buyers':len(np.unique(v[:,0])),'all_candidates':int(v[:,6].sum()),
                    'median_alternatives_same_cat':float(np.median(v[:,7])) if len(v) else None,
                    'full_256_history':int((v[:,5]==256).sum()),
                    'histories_over_128':int((v[:,5]>128).sum()),
                    'median_history_length':float(np.median(v[:,5])) if len(v) else None}
    out={'known_train_buyers_excluding_official':len(np.unique(np.concatenate(allbuyers))),
      'unambiguous_observed_candidate_occurrences':len(r),
      'unambiguous_first_raw_increment_event_positive_menus':len(q),
      'distinct_buyers_before_negative_filter':len(np.unique(q[:,0])),'counts':rows}
    (HERE/'inventory.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
