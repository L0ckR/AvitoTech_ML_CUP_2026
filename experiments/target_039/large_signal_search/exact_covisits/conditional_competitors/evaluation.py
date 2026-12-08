"""Validate exact competing donors, personal-history matching, conditional residual and oracle coverage."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import polars as pl

from ..data import FILES,VFILES,SHARED,WORK as EXACT
from ..exposures.data import WORK as EXP
from ...supervised_item_identity.evaluate import GRID,KEYS,fit_weight
from ...supervised_item_identity.crossed_context.evaluate import save
from ...supervised_item_identity.trajectory_choice.evaluate import extended
from ...supervised_item_identity.trajectory_choice.data import catalog
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,components,digest,merge,official_scorer

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-exact-conditional-competitors')


def arrays():
    cols=['q','wave','feed_id','item_id','category_id']
    query=pl.read_parquet(SHARED/'query.parquet',columns=cols)
    meta=pl.read_parquet(EXACT/'queries.parquet').sort('q')
    qr=np.memmap(EXACT/'query.bin','i4','r').reshape(-1,2)
    terms=np.load(EXACT/'terms.npy',mmap_mode='r')
    np.testing.assert_array_equal(meta['q'],np.arange(len(meta)))
    np.testing.assert_array_equal(query['q'],qr[:,0])
    np.testing.assert_array_equal(query['item_id'],terms[qr[:,1]])
    hist=np.memmap(EXACT/'history.bin','i4','r').reshape(-1,3)
    assert np.min(query['category_id'].to_numpy())>=0
    return query,meta,hist


def prepare():
    WORK.mkdir(exist_ok=True)
    query,meta,hist=arrays()
    n=np.bincount(query['q'].to_numpy())
    size=np.digitize(n,[51,120])
    h=np.bincount(hist[:,0],minlength=len(meta))
    hb=np.digitize(h,[1,5,17,65,129])
    wave=(meta['wave']=='v').to_numpy().astype('i4')
    cell=100*wave+10*size+hb
    user=meta['user_id'].to_numpy()
    rng=np.random.default_rng(203004)
    wrong=np.empty(len(meta),'i4')
    fallback=0
    for group in np.unique(cell):
        members=np.flatnonzero(cell==group)
        idx=rng.permutation(members)
        shift=next((j for j in range(1,len(idx)) if np.all((user[idx]!=user[np.roll(idx,j)])|(user[idx]==0))),None)
        if shift is None:
            fallback+=len(idx)
            for k in idx:
                pool=np.flatnonzero((wave==wave[k])&(size==size[k])&(np.arange(len(meta))!=k)&((user!=user[k])|(user[k]==0)))
                dist=np.abs(h[pool]-h[k]);wrong[k]=int(rng.choice(pool[dist==dist.min()]))
        else:
            wrong[idx]=np.roll(idx,shift)
    assert not ((wrong==np.arange(len(meta))) | ((user[wrong]==user)&(user>0))).any()
    query['category_id'].to_numpy().astype('i1').tofile(WORK/'categories.bin')
    wrong.tofile(WORK/'wrong.bin')
    src=HERE/'source.cpp'
    exe=WORK/'source'
    subprocess.run(['g++','-O3','-std=c++17',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe),str(EXACT),str(EXP),str(WORK)],check=True)
    save(HERE/'source.json',dict(candidates=len(query),queries=len(meta),history_swap_fallback=fallback,
         cpp_sha256=digest(src),source_exposures_sha256=digest(EXP/'raw.bin'),source_histories_sha256=digest(EXACT/'postings.bin'),
         query_sha256=digest(SHARED/'query.parquet'),features_sha256=digest(WORK/'scores.bin'),edges_sha256=digest(WORK/'edges.bin')))


def audit():
    rows=np.fromfile(WORK/'examples.bin','i4').reshape(-1,5)
    if len(rows)==0:
        return dict(samples=0)
    q,doc,chosen,rejected,anchor=rows.T
    assert np.all((chosen!=rejected)&(anchor!=chosen)&(anchor!=rejected))
    _,meta,history=arrays()
    terms=np.load(EXACT/'terms.npy')
    donor=pl.read_parquet(SHARED/'donors.parquet').sort('doc')
    np.testing.assert_array_equal(donor['doc'],np.arange(len(donor)))
    source=pl.read_parquet('/tmp/avito-shared-assortment/donors.parquet')
    assert donor['user_id'].n_unique()==len(donor) and np.min(donor['user_id'].to_numpy())>0
    known=meta['user_id'].to_numpy()
    assert not np.intersect1d(known[known>0],source['user_id'].to_numpy()).size and source['timestamp'].max()<meta['timestamp'].min()
    show=np.memmap(EXP/'raw.bin','i4','r').reshape(-1,3)
    seen=np.memmap(EXACT/'postings.bin','i4','r').reshape(-1,3)
    dset=np.unique(doc)
    examples=show[np.isin(show[:,1],dset)]
    ds={(int(b),int(a)):int(c>=8) for a,b,c in examples}
    donorhist=seen[np.isin(seen[:,1],dset)]
    dh={(int(b),int(a)) for a,b,_ in donorhist}
    qhist=history[np.isin(history[:,0],q)]
    qh={(int(a),int(b)) for a,b,_ in qhist}
    for u,d,p,n,h in rows:
        assert ds[(d,p)]==1 and ds[(d,n)]==0 and (d,h) in dh and (u,h) in qh
    independent=raw_examples(rows,meta,donor,terms)
    return dict(samples=len(rows),distinct_donors=len(dset),distinct_pairs=len(set(zip(terms[chosen],terms[rejected]))),
                source_last_timestamp=source['timestamp'].max(),query_first_timestamp=meta['timestamp'].min(),shared_known_buyers=0,
                original_parquet=independent)


def raw_examples(rows,meta,donor,terms):
    chosen=[]
    wave=meta['wave'].to_numpy()
    for name in ('h','v'):
        rr=rows[wave[rows[:,0]]==name]
        if len(rr):
            chosen.extend(rr[np.linspace(0,len(rr)-1,min(6,len(rr)),dtype=int)])
    requests={'train':{},'val':{}}
    qkeys=meta['feed_id'].to_numpy()
    dkeys=donor['feed_id'].to_numpy()
    for idx,(q,d,a,b,h) in enumerate(chosen):
        oracle=tuple(map(int,terms[[a,b,h]]))
        requests['train'].setdefault(int(dkeys[d]),[]).append(('donor',oracle))
        split='train' if wave[q]=='h' else 'val'
        requests[split].setdefault(int(qkeys[q]),[]).append(('query',oracle))
    opened=0
    for split,files in [('train',FILES),('val',VFILES)]:
        wanted=requests[split]
        if not wanted: continue
        folders,part,_=catalog(split)
        paths={int(Path(p).name.split('-')[1]):p for p in files}
        by_file={}
        for feed in wanted:
            shard=int(folders[part[feed]].name)
            by_file.setdefault(shard,[]).append(feed)
        for shard,feeds in by_file.items():
            position=pl.col('pos') if split=='train' else pl.lit(None).alias('pos')
            raw=(pl.scan_parquet(paths[shard]).select('feed_id','item_id','category_id','history__item_id',position,'target')
                 .filter(pl.col('feed_id').is_in(feeds)).collect())
            assert len(raw)==len(feeds)
            opened+=1
            for f,ids,cat,past,pos,target in raw.iter_rows():
                for role,(a,b,h) in wanted[f]:
                    assert h not in (a,b) and h in past
                    ia,ib=ids.index(a),ids.index(b)
                    if role=='donor':
                        last=max(v for v,t in zip(pos,target) if t)
                        assert target[ia] and not target[ib] and pos[ia]<=last and pos[ib]<=last
                    else:
                        assert cat[ia]==cat[ib]
    return dict(triples=len(chosen),raw_shards=opened)


def pair_evidence(z,y,base=None):
    a,h=z[:,1],z[:,2]
    split=y[a]!=y[h]
    delta=y[a].astype('i4')-y[h].astype('i4')
    def accuracy(margin):
        v=margin[split]*delta[split]
        return dict(correct=int((v>0).sum()),wrong=int((v<0).sum()),ties=int((v==0).sum()),
                    accuracy=float(np.mean((v>0)+.5*(v==0))) if len(v) else None)
    result=dict(edge_count=len(z),sum_donor_votes=int(z[:,5].sum()),discordant=int(split.sum()),
                with_unmatched_donor=int((z[:,3]>z[:,5]).sum()),discordant_with_unmatched_donor=int((split&(z[:,3]>z[:,5])).sum()),
                pooled=accuracy(z[:,4]),other_donors=accuracy(z[:,4]-z[:,6]),matched=accuracy(z[:,6]),
                matched_residual=accuracy(z[:,6]-z[:,5]*z[:,4]/(2+z[:,3])))
    if base is not None:
        result['base']=accuracy(base[a]-base[h])
    return result


def measure():
    query,meta,_=arrays()
    d,v=inputs();f,i,y,b,t,cal=[d[k] for k in ('f','i','y','b','t','prior')]
    st,n=components(f)
    ix=(query['wave']=='v').to_numpy()
    expected=pl.DataFrame({'feed_id':f,'item_id':i})
    assert query.filter(pl.Series(ix)).select(KEYS).cast(expected.schema).equals(expected)
    source=json.loads((HERE/'source.json').read_text())
    assert source['features_sha256']==digest(WORK/'scores.bin') and source['edges_sha256']==digest(WORK/'edges.bin')
    scores=np.memmap(WORK/'scores.bin','f4','r').reshape(len(query),6)[ix]
    w,real,sham,ws,rs,ss=scores.T
    assert np.isfinite(scores).all() and np.all(real[rs==0]==0) and np.all(sham[ss==0]==0)
    edges=np.fromfile(WORK/'edges.bin','i4').reshape(-1,9)
    historical=edges[(~ix[edges[:,1]])&(edges[:,5]>0)]
    historical_result=pair_evidence(historical,pl.read_parquet(SHARED/'query.parquet',columns=['target'])['target'].to_numpy())
    edges=edges[ix[edges[:,1]]]
    offset=int(ix.argmax())
    assert not ix[:offset].any() and ix[offset:].all()
    edges[:,1:3]-=offset
    judge=official_scorer()
    models={'base':b}
    coeff={}
    for tag,base,x in [('crowd','base',w),('personal_only','base',real),('sham_only','base',sham),
                          ('crowd_personal','crowd',real),('crowd_sham','crowd',sham)]:
        models[tag],coeff[tag]=fit_weight(models[base],x,d)
    models['crowd_sham_fixed']=merge(models['crowd'],sham,coeff['crowd_personal']['weight'])
    models['sham_only_fixed']=merge(b,sham,coeff['personal_only']['weight'])
    result=dict(grid=GRID,source=source,raw_replay=audit(),historical_12000_labeled_queries=historical_result,protected_base_sha256=v['prior_sha256'],
                judge_sha256=v['judge_sha256'],coefficients=coeff,waves={})
    for wave,m in [('protected',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy,bb,pr,ph,pw=[x[m] for x in (f,i,y,b,rs,ss,ws)]
        start,length=components(ff)
        ref=assess(bb,ff,ii,yy,judge)
        evaluated={name:assess(s[m],ff,ii,yy,judge) for name,s in models.items()};evaluated['base']=ref
        coverage={}
        for name,degree in [('personal',pr),('sham',ph),('crowd',pw)]:
            mask=degree>0
            ideal=bb.copy()
            ideal[mask & (yy>0)]=np.max(bb)+2
            ideal[mask & (yy==0)]=np.min(bb)-2
            best=assess(ideal,ff,ii,yy,judge)
            coverage[name]=dict(feeds=int(np.maximum.reduceat(mask,start).sum()),candidates=int(mask.sum()),
                 positives=int(yy[mask].sum()),deep_positives=int((mask&(yy>0)&(ref['rank']>30)).sum()),
                 eligible_pairs=int(degree.sum()/2),oracle_delta=float((best['ndcg']-ref['ndcg']).mean()),
                 oracle_remaining_to_039=float(.39-best['ndcg'].mean()))
        contrasts=[(k,'base') for k in models if k!='base']+[
            ('crowd_personal','crowd'),('crowd_personal','crowd_sham'),('crowd_personal','crowd_sham_fixed'),
            ('personal_only','sham_only'),('personal_only','sham_only_fixed')]
        z=edges[m[edges[:,1]] & (edges[:,5]>0)]
        result['waves'][wave]=dict(feeds=len(start),positives=int(yy.sum()),full_ndcg={k:e['summary']['ndcg'] for k,e in evaluated.items()},
             coverage=coverage,comparisons={a+'_minus_'+b:extended(evaluated[a],evaluated[b],yy,ff) for a,b in contrasts},
             actual_edges=pair_evidence(z,y,b))
        print(wave,coverage['personal'],result['waves'][wave]['comparisons']['crowd_personal_minus_base']['delta'],flush=True)
    save(HERE/'results.json',result)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('step',choices=['prepare','evaluate','all']);opt=arg.parse_args()
    if opt.step in ['prepare','all']:prepare()
    if opt.step in ['evaluate','all']:measure()
