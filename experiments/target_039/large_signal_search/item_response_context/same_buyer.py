"""Separate exact-buyer persistence from exact-item persistence and ordinary time drift."""
import numpy as np
from .bank import WORK,DT,save


def main():
    with np.load(WORK/'own-observations.npz') as a:d={k:a[k] for k in a.files}
    with np.load(WORK/'docs.npz') as a:ts=a['time'];uid=a['uid']
    ids=np.load(WORK/'ids.npy');obs=np.memmap(WORK/'grouped.bin',dtype=DT,mode='r')
    ix=np.searchsorted(ids,d['item']); assert np.array_equal(ids[ix],d['item'])
    unique=np.unique(ix);left=np.searchsorted(obs['item'],unique);right=np.searchsorted(obs['item'],unique,side='right');beg=dict(zip(unique,left));end=dict(zip(unique,right))
    pred=np.zeros_like(d['current']);active=np.zeros(len(ix),bool);hours=[];position=[]
    for j,k in enumerate(ix):
        a,b=beg[k],end[k]
        if a==b:continue
        ob=obs[a:b];h=abs(ts[ob['doc']].astype('i8')-d['time'][j]);dp=np.abs(ob['pos'].astype('i4')-d['position'][j]);size=d['size'][j]
        same_size=(ob['size']<=50)==(size<=50); same_size&=(ob['size']>=120)==(size>=120)
        eligible=np.flatnonzero((h<=86400)&(dp<=5)&same_size)
        if not len(eligible):continue
        q=eligible[np.argmin(dp[eligible]+h[eligible]/28800+np.abs(np.log(ob['size'][eligible]/size)))]
        assert uid[ob['doc'][q]]!=d['uid'][j]
        active[j]=True;pred[j]=ob['x'][q]
        hours.append(h[q]/3600);position.append(int(dp[q]))
    eligible=np.flatnonzero(active);rng=np.random.default_rng(481038);shuf=rng.permutation(eligible)
    _,at=np.unique(d['uid'][shuf],return_index=True);distinct=shuf[at]
    out={}
    for k,j in [('all_rows',eligible),('one_per_buyer',distinct)]:
        e0=abs(d['current'][j]-d['own'][j]);e1=abs(d['current'][j]-pred[j])
        out[k]={'rows':len(j),'buyers':len(np.unique(d['uid'][j])),'mae_own':e0.mean(0).tolist(),'mae_foreign':e1.mean(0).tolist(),
                'own_more_accurate_half_ties':((e0<e1)+.5*(e0==e1)).mean(0).tolist()}
    save('same_buyer',dict(median_foreign_source_gap_hours=float(np.median(hours)),median_foreign_position_gap=float(np.median(position)),counts=out))


if __name__=='__main__':main()
