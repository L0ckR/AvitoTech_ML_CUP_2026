"""Replay source identities, complete menus, fixed-margin null, and exact Luce derivatives."""
import json
import numpy as np
import polars as pl

from .stage import HERE,ROOT,W,load,save,NB,CUT
from .native import lib,ptr


def one_cell(n,pos,last,cat):
    size=sum(n>=t for t in [10,20,30,50,80,120,180])
    pb=sum(pos>=p for p in [1,2,3,4,5,6,7,8,9,10,12,15,20,25,30,40,50,65,80,100,125,150,200,250])
    d=last-pos
    if d<=1:e=d
    elif d==2:e=2 if last<30 else 3
    elif d<=5:e=4
    elif d<=12:e=5
    elif d<=32:e=6
    else:e=7
    return ((size*25+pb)*8+e)*64+cat


def mathcheck():
    ids=np.array([1,2,0,3,3,2,1,0],'i4');off=np.array([0,4,8],'i4')
    q=np.array([.2,.4,.3,.1,.35,.15,.4,.1],'f4')
    b=np.array([0.,.8,-.4,.17])
    y=np.array([0,1,0,0,1,0,0,0]);truth=np.bincount(ids,weights=y,minlength=4)
    def loss(t):
        w=np.exp(t);return (np.log(np.add.reduceat(q*w[ids],off[:-1]))-np.add.reduceat(y*np.log(q*w[ids]),off[:-1])).sum()
    defects=[]
    for independent in [False,True]:
        e=np.zeros(4);v=e.copy()
        lib().moments(2,4,int(independent),1,1,*ptr(off,ids,q,np.exp(b),e,v))
        gg=[];vv=[]
        for k in range(1,4):
            s=b.copy() if not independent else np.zeros_like(b);s[k]=b[k]
            h=1e-4;d=np.eye(4)[k]*h
            g=(loss(s+d)-loss(s-d))/(2*h)
            curv=(loss(s+d)+loss(s-d)-2*loss(s))/h**2
            gg.append(abs(g-e[k]+truth[k]));vv.append(abs(curv-v[k]))
        defects.append(dict(max_gradient_error=max(gg),max_diagonal_hessian_error=max(vv)))
    assert max(v['max_gradient_error'] for v in defects)<1e-7 and max(v['max_diagonal_hessian_error'] for v in defects)<1e-6
    return defects


def main():
    branches={s:load(s,['f','uid','time','size','chosen','item','cell','off','y']) for s in ('train','hold')}
    paths=sorted((ROOT/'train').glob('[0-9][0-9][0-9]'))
    g=np.concatenate([np.load(p/'feed.npy') for p in paths]);t=np.concatenate([np.load(p/'timestamp.npy') for p in paths])
    u=np.concatenate([np.load(p/'uid.npy') for p in paths]);stride=int(g.max())+1
    earliest=np.full(int(u.max())+1,np.iinfo('i8').max,'i8')
    np.minimum.at(earliest,u,t.astype('i8')*stride+g)
    excluded=np.load('/tmp/avito-production-budget-audit/excluded.npy')
    rawpaths=json.loads(open('/tmp/avito-prospective-choices/inventory.json').read());source=[rawpaths[s] for s in sorted(rawpaths)]
    output={}
    rng=np.random.default_rng(7741)
    for tag,d in branches.items():
        assert np.all(d['uid']>0) and not np.isin(d['uid'],excluded).any()
        np.testing.assert_array_equal(earliest[d['uid']],d['time'].astype('i8')*stride+d['f'])
        assert np.all(d['time']<CUT) if tag=='train' else np.all(d['time']>=CUT)
        assert np.array_equal(np.add.reduceat(d['y'],d['off'][:-1]),np.ones(len(d['f']),'i4'))
        sham=np.load(W/f'{tag}-sham.npy');start=d['off'][:-1];true=d['chosen']
        np.testing.assert_array_equal(np.bincount(d['cell'][start+true],minlength=NB),np.bincount(d['cell'][start+sham],minlength=NB))
        assert np.all((sham>=0)&(sham<d['size']))
        targets=rng.choice(len(start),96,False);where={int(d['f'][ix]):int(ix) for ix in targets}
        rebuilt=0;rows=0
        for p,raw in zip(paths,source):
            feeds=np.load(p/'feed.npy');wanted=[int(k) for k in feeds if int(k) in where]
            if not wanted:continue
            df=pl.scan_parquet(raw).filter(pl.col('feed_id').is_in(wanted)).select('feed_id','user_id','timestamp','item_id','pos','category_id','target').collect()
            for row in df.iter_rows(named=True):
                j=where[row['feed_id']];a,c=d['off'][j:j+2];order=np.argsort(row['item_id']);ix=np.argsort(d['item'][a:c])
                np.testing.assert_array_equal(np.array(row['item_id'])[order],d['item'][a:c][ix])
                np.testing.assert_array_equal(np.array(row['target'])[order],d['y'][a:c][ix])
                cell=[one_cell(c-a,int(pos),max(row['pos']),cat) for pos,cat in zip(row['pos'],row['category_id'])]
                np.testing.assert_array_equal(np.array(cell)[order],d['cell'][a:c][ix]);assert row['user_id']==d['uid'][j] and row['timestamp']==d['time'][j]
                rebuilt+=1;rows+=c-a
        assert rebuilt==len(targets)
        output[tag]=dict(checked_first_buyers=len(start),held_uid_overlap=0,source_cases_replayed=rebuilt,
            individual_row_replays=int(rows),sham_changed=int(np.sum(sham!=true)),sham_per_nuisance_count_preserved=True)
    save(HERE/'audit.json',dict(staging=output,derivatives=mathcheck(),input_shards=len(paths)))


if __name__=='__main__':main()
