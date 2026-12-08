"""Direct Python set intersections across 64 entire official slates, with raw key and buyer checks."""
import ctypes
import json
import os
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from ..release.features import OUT,VAL,SHARED
from ..recent.data import WORK as RECENT
from .data import HERE, WORK, EDGES
from ...supervised_item_identity.crossed_context.evaluate import save
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,components,digest,official_scorer


def load(root,key):
    return np.load(root/(key+'.npy'),mmap_mode='r')


def load_bank(name,root,raw):
    terms=load(root,'terms')
    qoff,hoff=[load(root,k) for k in ('query_off','hist_off')]
    iid,hist=[load(root,k) for k in ('query_item','history')]
    decoded=np.where(iid<0,0,terms[iid.clip(min=0)])
    np.testing.assert_array_equal(qoff,np.r_[0,np.cumsum(raw['item_id'].list.len().to_numpy())])
    expected=raw['item_id'].list.sort().explode().to_numpy()
    np.testing.assert_array_equal(decoded,expected)
    source_hist=raw['history__item_id'].to_list()
    for j,x in enumerate(source_hist):
        ids=np.unique([t for t in x if t and t>0])
        np.testing.assert_array_equal(terms[hist[hoff[j]:hoff[j+1]]],ids)
    donors=pl.read_parquet((SHARED if name=='old' else RECENT)/'donors.parquet').sort('user_id')
    uid,doc,when=[donors[k].to_numpy() for k in ('user_id','doc','timestamp')]
    assert np.all(uid[1:]>uid[:-1]) and min(uid)>0 and max(when)<raw['timestamp'].min()
    user=raw['user_id'].to_numpy()
    index=np.searchsorted(uid,user).clip(max=len(uid)-1)
    own=np.where(uid[index]==user,doc[index].astype('i4'),-1)
    np.testing.assert_array_equal(own,load(root,'excluded_doc'))
    edges=np.memmap(WORK/f'val-{name}.bin',mode='r',dtype=EDGES)
    receipt=json.loads((HERE/f'val-{name}.json').read_text())
    assert digest(WORK/f'val-{name}.bin')==receipt['edge_sha256']
    assert np.all(edges['i']<=edges['j']) and np.all(edges['i'][1:]>=edges['i'][:-1])
    return dict(iid=iid,hist=hist,qoff=qoff,hoff=hoff,ip=load(root,'indptr'),docs=load(root,'docs'),owned=own,
                meta=load(WORK,f'val-{name}'),edges=edges,n_docs=len(donors),
                checked_feed_keys=raw.height,checked_item_keys=len(expected),checked_history_keys=len(hist),
                actual_self_overlap=int((own>=0).sum()),max_source_timestamp=int(np.max(when)))


def sampling(allbanks):
    root=allbanks['old']; off=root['qoff'];ng=len(off)-1
    flag={}
    for name,b in allbanks.items():
        e=b['edges']
        ix=np.searchsorted(off[1:],e['i'],side='right')
        flag[name]=np.bincount(ix,weights=e['p']>0,minlength=ng)>0
    history=np.diff(root['hoff'])>0
    code=flag['old'].astype(int)+2*flag['recent']
    rng=np.random.default_rng(872630)
    selected=set()
    for mask in [code==3,code==2,code==1,(code==0)&history,(code==0)&~history]:
        pool=np.flatnonzero(mask)
        selected.update(rng.choice(pool,min(12,len(pool)),replace=False).tolist())
    selected.update(rng.choice(np.setdiff1d(np.arange(ng),list(selected)),64-len(selected),replace=False))
    return np.array(sorted(selected))


def local(b,j):
    lo,hi=b['qoff'][j:j+2]
    hs,he=b['hoff'][j:j+2]
    i=b['iid'][lo:hi];h=b['hist'][hs:he]
    ptr,docs=b['ip'],b['docs']
    D={int(k):set(docs[ptr[k]:ptr[k+1]].tolist()) for k in np.unique(np.r_[i,h]) if k>=0}
    D[-1]=set()
    return int(lo),i,h,D


def reference(i,h,D,excluded=-1):
    seen={k:vs-{excluded} for k,vs in D.items()}
    supporters=[seen[int(x)] for x in i]
    counts=Counter(d for members in supporters for d in members)
    interests=defaultdict(set)
    for t in h:
        for d in seen[int(t)]:interests[d].add(t)
    meta=np.array([(len(v),sum(bool(interests[d]-{t}) for d in v)) for t,v in zip(i,supporters)],dtype='f4')
    pairs={}; all_mass=np.zeros(len(i)); max_k=0;eligible=0
    for a,b in combinations(range(len(i)),2):
        m=supporters[a]&supporters[b]
        if not m:continue
        weight=personal=0.
        for d in m:
            k=counts[d]
            assert k>=2
            max_k=max(max_k,k)
            w=1/(k-1)
            weight+=w
            if interests[d]-{i[a],i[b]}:personal+=w
        pairs[(a,b)]=(weight,personal)
        all_mass[a]+=weight;all_mass[b]+=weight
    unit=np.array([sum(counts[d]>=2 for d in ds) for ds in supporters])
    np.testing.assert_allclose(all_mass,unit,atol=1e-11,rtol=0)
    eligible=sum(k>=2 for k in counts.values())
    return pairs,meta,unit,max_k,eligible


def legacy_edges(b,start,n):
    e=b['edges'];low,high=np.searchsorted(e['i'],[start,start+n])
    sub=e[low:high]
    assert np.all(sub['j']<start+n)
    return {(int(row['i'])-start,int(row['j'])-start):(float(row['w']),float(row['p'])) for row in sub}


def verify(expected,actual):
    assert expected.keys()==actual.keys()
    max_abs=np.zeros(2)
    for e,val in expected.items():
        diff=np.abs(np.array(val)-actual[e])
        max_abs=np.maximum(max_abs,diff)
        np.testing.assert_allclose(actual[e],val,atol=3e-6,rtol=8e-6)
    return max_abs


def injected(b,probe):
    """Run the deployed native network on real subgraphs while forcing present buyers out."""
    roots=sorted(WORK.glob('network-*.so'))
    lib=WORK/('network-'+digest(HERE/'network.cpp')[:14]+'.so')
    assert lib in roots
    net=ctypes.CDLL(str(lib)).network
    nd=np.ctypeslib.ndpointer
    net.argtypes=[ctypes.c_int,ctypes.c_int]+[nd(dtype=d,flags='C_CONTIGUOUS') for d in ('i8','i4','i8','i4','i8','i4','i4')]+[ctypes.c_char_p,nd(dtype='f4',flags='C_CONTIGUOUS')]
    with TemporaryDirectory() as tmp:
        overlap=changed=0;maximum=np.zeros(2)
        for l,(i,h,D,doc) in enumerate(probe):
            allterms=sorted(k for k in D if k>=0)
            allbuyers=np.unique([v for s in D.values() for v in s]).astype('i4')
            index={k:j for j,k in enumerate(allterms)}
            pp=np.r_[0,np.cumsum([len(D[k]) for k in allterms])].astype('i8')
            docs=np.searchsorted(allbuyers,np.concatenate([sorted(D[k]) for k in allterms])).astype('i4')
            cc=np.array([index.get(k,-1) for k in i],'i4');hh=np.array([index[k] for k in h],'i4')
            blocked=np.array([np.searchsorted(allbuyers,doc)],'i4');assert allbuyers[blocked[0]]==doc
            output=Path(tmp)/f'{l}.bin'
            m=np.zeros((len(i),2),'f4')
            ret=net(1,len(allbuyers),np.array([0,len(i)],'i8'),cc,np.array([0,len(h)],'i8'),hh,pp,docs,blocked,os.fsencode(output),m)
            assert ret==0
            e=np.fromfile(output,dtype=EDGES)
            got={(int(x['i']),int(x['j'])):(float(x['w']),float(x['p'])) for x in e}
            want,meta,_,_,_=reference(i,h,D,doc)
            delta=verify(want,got);maximum=np.maximum(maximum,delta)
            np.testing.assert_array_equal(m,meta)
            plain=reference(i,h,D,-1)[0]
            changed+=sum(plain[k]!=want.get(k) for k in plain)
            overlap+=1
        assert overlap>=2 and changed>=overlap
    return dict(artificial_own_buyer_cases=overlap,changed_edge_counts=changed,
                max_error_if_excluded=maximum.tolist())


def audit_graph():
    raw=pl.read_parquet(str(VAL/'*.parquet'),columns=['feed_id','user_id','timestamp','item_id','history__item_id']).sort('feed_id')
    assert raw['feed_id'].n_unique()==len(raw)
    bks={k:load_bank(k,r,raw) for k,r in [('old',OUT['val']),('recent',RECENT/'val')]}
    groups=sampling(bks)
    out=dict(seed=872630,feeds=[int(raw['feed_id'][int(k)]) for k in groups],banks={})
    for name,b in bks.items():
        mx=np.zeros(2); mass_error=0.;total_pos=total_edge=pop=0;per=zero=edges_zero=0;max_degree=0;total_rows=0
        probe=[]
        for j in groups:
            lo,i,h,D=local(b,j)
            oracle,meta,unit,max_k,eligible=reference(i,h,D,int(b['owned'][j]))
            got=legacy_edges(b,lo,len(i))
            mx=np.maximum(mx,verify(oracle,got))
            np.testing.assert_array_equal(meta,b['meta'][lo:lo+len(i)])
            realized=np.zeros(len(i))
            for (a,c),(w,_) in got.items():realized[a]+=w;realized[c]+=w
            eps=np.max(np.abs(realized-unit));mass_error=max(mass_error,eps)
            np.testing.assert_allclose(realized,unit,rtol=8e-6,atol=5e-6)
            positive=sum(v[1]>0 for v in got.values())
            per+=positive>0;zero+=positive==0;edges_zero+=not bool(got)
            total_pos+=positive;total_edge+=len(got);max_degree=max(max_degree,max_k)
            pop+=eligible;total_rows+=len(i)
            if positive and len(probe)<6:
                canddoc=Counter(d for k in i for d in D[k])
                hdoc=Counter(d for k in h for d in D[k])
                doc=max((d for d in canddoc if canddoc[d]>=2),key=lambda d:(hdoc[d]>0,canddoc[d],-d))
                probe.append((i,h,D,doc))
        out['banks'][name]=dict(**{k:b[k] for k in ('checked_feed_keys','checked_item_keys','checked_history_keys','actual_self_overlap','max_source_timestamp')},
                sampled_rows=total_rows,all_edges=total_edge,personal_edges=total_pos,feeds_with_personal=per,feeds_no_personal=zero,
                feeds_without_any_edges=edges_zero,distinct_buyers_per_feed_summed=pop,maximum_listings_for_one_donor=max_degree,
                max_edge_abs=mx.tolist(),max_row_sum_minus_number_of_distinct_buyers=mass_error,**injected(b,probe))
    return out


def oracle():
    from scipy.sparse import coo_matrix
    from ...target_guided_updates.consensus.evaluate import inputs
    from .data import CHOICE
    target=HERE/'target-results.json'
    if not target.exists():return None
    report=json.loads(target.read_text())
    d,_=inputs();b=d['b']
    f,i,y,t=[d[k] for k in ('f','i','y','t')]
    names=['percent_cos',*[f'percent_f{j}' for j in range(1,6)]]
    q=pl.read_parquet(CHOICE/'val/rows.parquet',columns=['feed_id','item_id',*names])
    np.testing.assert_array_equal(q['feed_id'],f);np.testing.assert_array_equal(q['item_id'],i)
    arr=np.nan_to_num(q.select(names).to_numpy().astype('f4'),nan=.5)-.5
    starts,ns=components(f)
    top=np.repeat(np.maximum.reduceat(b,starts),ns)
    blocks=[]
    for bank in ('old','recent'):
        deg,own=load(WORK,f'val-{bank}').T
        e=np.memmap(WORK/f'val-{bank}.bin',dtype=EDGES,mode='r')
        features=np.column_stack([arr,own>0,np.log1p(own)/(1+np.log1p(deg)),
                                  np.exp(np.maximum(b-top,-20)),np.tanh((b-top+1)/2)]).astype('f4')
        weighted=[];counts=[];degrees=[];means=[]
        for key in ['w','p']:
            z=e[e[key]>0]
            a=np.r_[z['i'],z['j']];v=np.r_[z[key],z[key]]
            matrix=coo_matrix((v,(a,np.r_[z['j'],z['i']])),shape=(len(f),len(f))).tocsr()
            total=np.asarray(matrix.sum(axis=1)).ravel()
            counts.append(total);degrees.append(np.diff(matrix.indptr))
            means.append((matrix@features)/(1+total[:,None]))
        base=np.column_stack((np.log1p(counts[0]),counts[0]/(2+deg),np.log1p(counts[1]),counts[1]/(2+own),
                              np.log1p(degrees[0]),np.log1p(degrees[1]))).astype('f4')
        blocks.extend((base,*means))
    x=np.column_stack(blocks)
    del blocks
    w=np.array(report['weights']['real'])
    pred=(b.astype(float)+x@w).astype('f4')
    out={}
    judge=official_scorer()
    for tag,use in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        orig=assess(b[use],f[use],i[use],y[use],judge)
        new=assess(pred[use],f[use],i[use],y[use],judge)
        delta=new['ndcg']-orig['ndcg']
        np.testing.assert_allclose(delta.mean(),report['results']['real'][tag]['delta'],rtol=0,atol=1e-13)
        out[tag]=dict(actual_delta=float(delta.mean()),oracle_choose_base_or_real=float(np.maximum(delta,0).mean()),
                      positive_feeds=int((delta>1e-12).sum()),negative_feeds=int((delta< -1e-12).sum()),
                      inactive_feeds=int((np.abs(delta)<=1e-12).sum()))
    return out


if __name__=='__main__':
    out=audit_graph()
    capacity=oracle()
    if capacity is not None:out['per_feed_oracle']=capacity
    save(HERE/'audit.json',out)
    print({k:(v['sampled_rows'],v['all_edges'],v['personal_edges'],v['max_edge_abs']) for k,v in out['banks'].items()},capacity,flush=True)
