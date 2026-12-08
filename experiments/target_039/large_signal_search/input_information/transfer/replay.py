"""Independently rebuild a sample from raw parquet and check same-lag diagnostic."""
import json
import numpy as np
import polars as pl
from .stage import contacts, HERE, WORK, CURRENT
from ...sequential_transducer.data import Shard, parts, vectors, RAW


def reference_contacts(ids,cat,kind,source):
    links=[]
    for p,item in enumerate(ids):
        if item<=0:continue
        q=next((q for q in range(p+1,len(ids)) if ids[q]==item and source[q]>0),None)
        if q is None:continue
        others=[r for r in range(p+1,len(ids)) if source[r]>0 and ids[r]>0 and ids[r]!=item and cat[r]==cat[q] and kind[r]==kind[q]]
        if others:links.append((p,q,min(others,key=lambda r:abs(r-q))))
    return links


def main():
    archive=dict(np.load(CURRENT))
    keys=archive['f'][archive['off'][:-1]]
    features=np.load(WORK/'val.npy',mmap_mode='r')
    rawpaths=sorted((RAW['val']/'impressions').glob('*.parquet'))
    counts={k:np.zeros((2,3),'i8') for k in ('early','late')}
    n_checked=nt=n_links=0; worst=0.
    bank=vectors('val')
    for part in parts('val'):
        sh=Shard('val',part)
        raw=pl.read_parquet(rawpaths[part],columns=['feed_id','item_id','category_id','item_id__embedding_idx','history__item_id','history__category_id','history__event_type','history__event_source','history__item_id__embedding_idx']) if part%4==0 else None
        for j,n in enumerate(sh.hlen):
            g=int(np.searchsorted(keys,sh.feed[j]))
            ids,cat,typ,src=(v[j,:int(n)] for v in [sh.hid,sh.hcat,sh.htype,sh.hsource])
            p,q,r=contacts(ids,cat,typ,src)
            tag=next((k for k in counts if archive[k][g]),None)
            if tag:
                obs=(src[p]>0)
                # Choose the nearest control at either side of the witness.
                for level,m in enumerate((obs & (abs(q-r)==1),obs & (abs(q-r)<=3))):
                    counts[tag][level]+=[m.sum(),(src[p[m]]==src[q[m]]).sum(),(src[p[m]]==src[r[m]]).sum()]
            if raw is None or j%37:continue
            row=raw.row(j,named=True)
            fields=[row['history__'+name][:128] for name in ['item_id','category_id','event_type','event_source']]
            assert row['feed_id']==keys[g] and all(np.array_equal(x,y) for x,y in zip(fields,[ids,cat,typ,src]))
            expected=reference_contacts(*fields)
            assert expected==list(zip(p,q,r))
            raw_source=fields[3];kept={}
            for event,older,other in expected:
                if raw_source[event]==0:kept.setdefault(fields[0][event],(event,older,other))
            raw_ids=np.array(row['item_id']);order=np.argsort(raw_ids)
            raw_cat=np.array(row['category_id'])[order]
            index=np.array(row['item_id__embedding_idx'])[order]
            raw_v=bank[index.clip(0)].astype('f8');raw_v[index<0]=0
            raw_v/=np.maximum(np.linalg.norm(raw_v,axis=1,keepdims=True),1)
            check=np.zeros((len(order),2,36),'f8')
            for p0,q0,r0 in kept.values():
                hi=row['history__item_id__embedding_idx'][p0]
                unit=bank[hi].astype('f8') if hi>=0 else np.zeros(128)
                unit/=max(1.,np.linalg.norm(unit))
                eq=raw_cat==fields[1][p0]
                sim=raw_v@unit
                mass=np.exp(5*sim)*(1.+2*eq)
                mass=np.minimum(mass/mass.mean(),8)
                group=0 if fields[2][p0] in [1,4,7] else 1 if fields[2][p0] in [2,3] else 2
                for arm,cnt in enumerate((q0,r0)):
                    col=(2*group+(p0>=16))*3+min(raw_source[cnt],3)-1
                    check[:,arm,col]+=(mass-mass.mean())/np.sqrt(len(kept))
                    check[:,arm,18+col]+=(eq-eq.mean())/np.sqrt(len(kept))
            sl=slice(archive['off'][g],archive['off'][g+1])
            np.testing.assert_array_equal(raw_ids[order],archive['i'][sl])
            error=np.max(np.abs(check-features[sl]))
            worst=max(worst,error);nt+=len(order);n_checked+=1;n_links+=len(expected)
    assert worst<2e-5
    info={'raw_groups':n_checked,'raw_candidates':nt,'raw_contact_links':n_links,
          'worst_abs_feature_error':float(worst),
          'strict_lag':{k:{str(lag):{'matched':int(n),'exact_accuracy':e/n,'other_accuracy':s/n}
                              for lag,(n,e,s) in zip((1,3),v)} for k,v in counts.items()}}
    (HERE/'audit.json').write_text(json.dumps(info,indent=2)+'\n');print(info)


if __name__=='__main__':main()
