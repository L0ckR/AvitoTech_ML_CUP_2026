"""Independent raw-list checks of positives, absence, ambiguity and their source locations."""
from collections import Counter
import numpy as np
import polars as pl
from ...sequential_transducer.stage import inventory
from .stage import HIST,WORK,HERE,write,load_shard


def alignment(old,new,soft):
    anchor=old[:8]
    if len(anchor)<8 or len(set(e[0] for e in anchor))<3:return 5,-1,-1
    matches=[j for j in range(len(new)-7) if new[j:j+8]==anchor]
    if not matches:return 6,-1,-1
    if len(matches)>1:return 7,-1,-1
    added=matches[0];tail=new[added:];shared=0
    for a,b in zip(old,tail):
        if a!=b:break
        shared+=1
    if soft and shared>=16:return 1,added,shared
    if len(tail)>len(old):return 10,added,shared
    if len(tail)<16:return 8,added,shared
    if len(tail)!=shared:return 9,added,shared
    return 1,added,shared


def expected(raw,after,when,soft):
    olds=list(zip(*[raw[k] for k in HIST]));news=list(zip(*[after[k] for k in HIST])) if after is not None else []
    if when in (0,2,3,4):status,added,overlap=when,-1,-1
    else:status,added,overlap=alignment(olds,news,soft)
    ids=np.asarray(raw['item_id']);target=np.asarray(raw['target'])
    result=np.zeros(len(ids),'u1')
    result[target==1]=5 if status in (2,3) else 4
    reason=np.zeros(len(ids),'u1');kind=np.full(len(ids),-1);source=kind.copy();slot=kind.copy()
    if status==1:
        before=Counter(e[0] for e in olds);fresh=Counter(e[0] for e in news[:added]);menu=Counter(ids)
        elsewhere=Counter(e[0] for e in news[added+overlap:])
        for k in np.flatnonzero(target==1):
            item=ids[k];count=fresh[item];flag=(item<=0)+2*(menu[item]!=1)+4*(before[item]>0)+8*(count>1)
            if soft and before[item]==0 and elsewhere[item]:flag+=32
            if count==1:
                j=next(j for j in range(added) if news[j][0]==item)
                if news[j][1]!=raw['category_id'][k]:flag+=16
            reason[k]=flag
            if flag&47:result[k]=3
            elif count==0:result[k]=2
            else:
                result[k]=1;slot[k]=j;kind[k]=news[j][2];source[k]=news[j][3]
    return status,added,overlap,result,reason,kind,source,slot


def main():
    rng=np.random.default_rng(376980)
    strata={};r=np.load(WORK/'roster.npz');starts=r['starts']
    for p in range(512):
        f,t,off=load_shard(p,('feed','timestamp','offset'))
        pa=[WORK/f'{p:03d}',WORK/'anchor16'/f'{p:03d}']
        c,cs=[np.load(a/'context.npy') for a in pa]
        a,b=[np.load(a/'status.npy') for a in pa]
        yes=np.add.reduceat((a==1).astype('i2'),off[:-1]);no=np.add.reduceat((a==2).astype('i2'),off[:-1])
        softno=np.add.reduceat((b==2).astype('i2'),off[:-1]);amb=np.add.reduceat((a==3).astype('i2'),off[:-1])
        flags={'strict_mixed_late':(yes>0)&(no>0)&(c[:,7]==2),'strict_mixed_early':(yes>0)&(no>0)&(c[:,7]==1),
               'strict_observed':(yes>0)&(no==0),'strict_absent':(no>0)&(yes==0),'strict_ambiguous':amb>0,
               'zero_increment':(c[:,6]==1)&(c[:,4]==0),'soft_only_absent':(softno>0)&(c[:,6]!=1),
               'divergent_tail':(cs[:,6]==1)&(c[:,6]==9),'extended_tail':(cs[:,6]==1)&(c[:,6]==10),
               'no_successor':c[:,6]==0,'anonymous':c[:,6]==2,'official':c[:,6]==3,'tied':c[:,6]==4,'no_anchor':c[:,6]==6}
        for k,m in flags.items():
            ids=np.flatnonzero(m)
            if not len(ids):continue
            sample=rng.choice(ids,size=min(len(ids),3),replace=False)
            strata.setdefault(k,[]).extend((int(p),int(j),int(f[j]),int(c[j,0]),int(c[j,1])) for j in sample)
    selection=set()
    for k,v in strata.items():
        for j in rng.choice(len(v),size=min(6,len(v)),replace=False):selection.add(v[j])
    source=inventory('train');parts={p for p,j,f,q,z in selection}|{q for p,j,f,q,z in selection if q>=0}
    lookup={}
    desired={f for p,j,f,q,z in selection}|{int(r['f'][starts[q]+z]) for p,j,f,q,z in selection if q>=0}
    frame=(pl.scan_parquet([str(source[p]) for p in parts]).select('feed_id','timestamp','user_id','item_id','item_id__embedding_idx','category_id','target',*HIST)
        .filter(pl.col('feed_id').is_in(pl.Series(list(desired),dtype=pl.Int32).implode())).collect())
    lookup={v['feed_id']:v for v in frame.iter_rows(named=True)}
    counts=np.zeros(6,'i8');other=np.zeros(6,'i8');verified=0
    for p,j,f,q,z in sorted(selection):
        raw=lookup[f];after=lookup[int(r['f'][starts[q]+z])] if q>=0 else None
        if after is not None:assert after['user_id']==raw['user_id'] and after['timestamp']>=raw['timestamp']
        offset=load_shard(p,('offset',))[0];use=slice(offset[j],offset[j+1])
        for soft in (False,True):
            path=(WORK/'anchor16' if soft else WORK)/f'{p:03d}'
            saved=np.load(path/'context.npy',mmap_mode='r')[j];initial=r['menu'][starts[p]+j]
            code=initial if initial!=0 or q<0 else -1
            meta,add,shared,status,reason,typ,src,slot=expected(raw,after,code,soft)
            assert (meta,add,shared)==(saved[6],saved[4],saved[5])
            for k,v in [('status',status),('reason',reason),('type',typ),('source',src),('slot',slot)]:
                np.testing.assert_array_equal(v,np.load(path/(k+'.npy'),mmap_mode='r')[use])
            count=np.bincount(status,minlength=6);other+=count if soft else 0;counts+=count if not soft else 0
        verified+=len(raw['target'])
    note=dict(strata_sampled=list(strata),raw_source_files=len(parts),old_menus=len(selection),raw_menus_read=len(frame),
       candidate_occurrences_verified=verified,strict_status_counts=counts.tolist(),anchor16_status_counts=other.tolist(),mismatches=0)
    write(HERE/'raw-replay.json',note);print(note,flush=True)
if __name__=='__main__':main()
