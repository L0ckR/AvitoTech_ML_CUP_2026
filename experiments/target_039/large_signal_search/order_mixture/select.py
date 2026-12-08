import json
from pathlib import Path
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.stats import rankdata
from .stage import HERE, WORK, FILES, NAMES, parts
from ..market.graph import RAW_VAL
from ...position_permutation import score

ACTIVE=list(range(30))+[35,36]
VERIFY=list(range(30,35))+list(range(37,41))
BINS=[23,50,119]
COUNT=16384
SEED=714109


def draw_order(values, ix, count, rng):
    # Weighted sampling without replacement by exponential clocks.
    cost=rng.exponential(size=len(ix))/np.maximum(values[ix],1e-8)
    return ix[np.argsort(cost,kind='stable')[:count]]


def fit_model(arr, size, use, dims, live, fake):
    z=design(arr,size,dims,live,use)
    w=design(arr,size,dims,fake,use)
    x=np.vstack((z,w))
    y=np.r_[np.ones(len(z)),np.zeros(len(w))]
    return lgb.train(dict(objective='binary',learning_rate=.075,num_leaves=31,min_data_in_leaf=160,
        lambda_l2=8,num_threads=4,verbosity=-1,force_col_wise=True,max_bin=95,seed=SEED),
        lgb.Dataset(x,label=y),num_boost_round=105)


def design(arr,size,dims,arm,indices):
    return np.column_stack((np.log1p(size[indices]),arr[indices,arm][:,dims])).astype('f4')


def get(model,arr,size,dims,arm,ix):
    return model.predict(design(arr,size,dims,arm,ix),num_threads=4)


def paired(s,n):
    return float(((s>n)+.5*(s==n)).mean())


def separation(s,n):
    ranks=rankdata(np.r_[s,n])
    return float((ranks[:len(s)].mean()-(len(s)+1)/2)/len(n))


def load():
    keys=[]; features=[]
    for p in sorted(WORK.glob('[0-9][0-9][0-9].parquet')):
        keys.append(pl.read_parquet(p));features.append(np.load(p.with_suffix('.npy')))
    meta=pl.concat(keys);arr=np.concatenate(features)
    assert len(keys)==len(parts)==64 and len(meta)==320058 and meta['feed_id'].n_unique()==len(meta)
    other=pl.read_parquet(score.HERE/'per_feed.parquet',columns=['feed_id','observed_pit','central80'])
    meta=meta.join(other,on='feed_id',how='left',maintain_order='left',validate='1:1')
    assert not meta['observed_pit'].null_count()
    return meta,arr


def assign_controls(anchors,ids,size,pos,time,seed):
    # Prefer identical label count and exact length; dates only break equal-length ties.
    rng=np.random.default_rng(seed)
    bins={}
    for j in rng.permutation(ids):
        bins.setdefault(int(pos[j]),{}).setdefault(int(size[j]),[]).append(j)
    out=np.empty(len(anchors),'i4')
    for t in rng.permutation(len(anchors)):
        j=anchors[t]
        pc=int(pos[j]);sz=int(size[j])
        if pc not in bins: pc=min(bins,key=lambda p:(abs(p-pc),p))
        by=bins[pc]
        ln=sz if sz in by else min(by,key=lambda v:(abs(v-sz),v))
        candidates=by[ln]
        pool=np.array(candidates)
        where=int(np.argmin(np.abs(time[pool].astype('i8')-time[j])))
        out[t]=candidates[where]
        candidates[where]=candidates[-1];candidates.pop()
        if not candidates: del by[ln]
        if not by: del bins[pc]
    return out


def main():
    meta,arr=load()
    f,n,t,u=[meta[k].to_numpy() for k in ('feed_id','size','timestamp','user_id')]
    rng=np.random.default_rng(SEED)
    cut=int(np.quantile(t,.25,method='lower'))
    train=t<cut
    later=~train&~np.isin(u,u[train&(u!=0)])
    first=np.flatnonzero(train); rows=np.flatnonzero(later)
    # One eligible later slate per known buyer, with anonymous feeds treated individually.
    rng.shuffle(rows)
    idkey=np.where(u[rows]>0,u[rows].astype('i8'),-1-f[rows].astype('i8'))
    rows=np.sort(rows[np.unique(idkey,return_index=True)[1]])
    pool=np.zeros(len(f),bool);pool[rows]=True
    randomarm=rng.random(len(f))
    pools={'new':pool&(randomarm<.38),'old':pool&(randomarm>=.38)&(randomarm<.79)&meta['central80'].to_numpy(),
           'random':pool&(randomarm>=.79)}
    bands=np.searchsorted(BINS,n)
    v=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select(pl.col('item_id').list.len().alias('size')).collect()['size'].to_numpy()
    quota=np.bincount(np.searchsorted(BINS,v),minlength=4)*COUNT/len(v)
    quota=np.floor(quota+.5).astype(int);quota[-1]+=COUNT-int(quota.sum())
    probs={}; report={}
    for typ,dims,real,fake,check in [('full',ACTIVE,0,1,2),('validation_only',VERIFY,0,1,2),
                                     ('half',ACTIVE,3,4,6),('half_validation',ACTIVE,5,6,4)]:
        model=fit_model(arr,n,first,dims,real,fake)
        model.save_model(str(WORK/(typ+'.txt')))
        rr=[0,1,2,7] if typ in ('full','validation_only') else [3,4,5,6]
        for arm in rr:
            z=np.zeros(len(f),'f4');z[rows]=get(model,arr,n,dims,arm,rows);probs[typ,arm]=z
        s,nu=probs[typ,real][rows],probs[typ,check][rows]
        report[typ]=dict(auc=separation(s,nu),paired=paired(s,nu))
    def choose(arm,seed):
        p=probs[arm,0 if arm=='full' else 3]
        odds=np.minimum(12,(1-p)/np.maximum(.005,p))
        g=np.random.default_rng(seed)
        return np.concatenate([draw_order(odds,np.flatnonzero(pools['new']&(bands==b)),int(quota[b]),g) for b in range(4)])
    selected=choose('full',SEED+1)
    # Prevent the target from participating in choosing the new feed cohort.
    meta[selected].write_parquet(WORK/'new-unlabeled.parquet')
    counts=pl.concat([pl.read_parquet(FILES[p['input']],columns=['feed_id','target']).select(
            'feed_id',pl.col('target').list.sum().cast(pl.Int32).alias('positives')) for p in parts])
    meta=meta.join(counts,on='feed_id',how='left',maintain_order='left',validate='1:1')
    pos=meta['positives'].to_numpy();assert pos.min()>=1
    arms={'new':selected}
    for j,tag in enumerate(('old','random')):
        avail=np.flatnonzero(pools[tag])
        arms[tag]=assign_controls(selected,avail,n,pos,t,SEED+4+j)
    combined=pl.concat([meta[idx].with_columns(pl.lit(k).alias('arm'),pl.Series('pair_id',np.arange(COUNT,dtype='i4'))) for k,idx in arms.items()])
    assert combined['feed_id'].n_unique()==len(combined)==3*COUNT
    used=combined.filter(pl.col('user_id')>0)['user_id'];assert used.n_unique()==len(used)
    out=WORK/'rosters.parquet';tmp=out.with_suffix('.partial');combined.write_parquet(tmp);tmp.replace(out)
    print('READY',out,len(combined),flush=True)
    np.savez(WORK/'preds.npz',**{k+'_'+str(a):v for (k,a),v in probs.items()})
    st_half=choose('half',SEED+6)
    groups={**arms,'one_half_only':st_half}
    evaluations={}
    for tag,ix in groups.items():
        def diag(q):
            return {k:paired(probs[k,a][q],probs[k,b][q]) for k,a,b in [
                ('full',0,2),('validation_only',0,2),('half_validation',5,6)]}
        evaluations[tag]={'all':diag(ix),'lengths':{str(b):diag(ix[bands[ix]==b]) for b in range(4)}}
    report['random_sanity']=paired(probs['full',1][rows],probs['full',2][rows])
    report['partial_order_power']=paired(probs['full',7][rows],probs['full',2][rows])
    matching={k:dict(same_size=float(np.mean(n[ix]==n[selected])),same_pos=float(np.mean(pos[ix]==pos[selected])),
            mean_abs_days=float(np.mean(np.abs(t[ix].astype('i8')-t[selected]))/86400),
            rows=int(n[ix].sum()),positives=int(pos[ix].sum())) for k,ix in arms.items()}
    report.update(cut=cut,train=len(first),eligible=len(rows),quota=quota.tolist(),pool={k:int(v.sum()) for k,v in pools.items()},matching=matching,selected_diagnostics=evaluations)
    (HERE/'selection.json').write_text(json.dumps(report,indent=2)+'\n')
    combined.write_parquet(HERE/'rosters.parquet',compression='zstd')
    print(report['selected_diagnostics'],flush=True)


if __name__=='__main__':
    main()
