"""Check whether historical amplitude can actually be recovered from the published normalized direction."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ...sequential_transducer.data import RAW,vectors

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-history-information')
COLS=['history__item_id','history__item_id__embedding_idx','history__category_id','history__event_type','history__event_source']

def save(name,obj):(HERE/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def main():
    WORK.mkdir(exist_ok=True)
    p=RAW['val']/'impressions'
    frame=pl.read_parquet(str(p/'*.parquet'),columns=['feed_id',*COLS]).sort('feed_id')
    h=frame[COLS[0]].list.len().to_numpy()
    assert h.max()<=256
    keep={'f':frame['feed_id'].to_numpy(),'len':h.astype('i4')}
    for tag,key,dt in zip(['id','idx','cat','type','source'],COLS,['i4','i4','i1','i1','i1']):
        k=np.full((len(h),256),-1,dt);a=frame[key].explode().drop_nulls().to_numpy()
        cursor=0
        for j,n in enumerate(h):
            k[j,:n]=a[cursor:cursor+n];cursor+=n
        assert cursor==len(a);keep[tag]=k
    np.savez(WORK/'history.npz',**keep)
    table=vectors('val');idx=keep['idx']
    sig=np.full(len(table),-1,'i1');amp=np.zeros(len(table),'f4');env=np.full(len(table),-1,'i1')
    first_fail=[];proper=[];gcdall=np.zeros(129,'i8');exact_all=np.zeros(len(table),bool)
    for start in range(0,len(table),32768):
        raw=np.asarray(table[start:start+32768]).astype('i2');v=raw.astype('f4')
        norm=np.sqrt(np.einsum('ij,ij->i',v,v));ok=norm>0
        # This is exactly the information supplied to item(hidden) by _vectors().
        direction=(v/np.maximum(norm,1)[:,None])*np.float32(np.sqrt(128.))
        rebuilt=np.rint(direction*np.float32(256./np.sqrt(128.))).astype('i2')
        literal=np.all(raw==rebuilt,axis=1);exact_all[start:start+len(raw)]=literal
        g=np.gcd.reduce(np.abs(raw),axis=1);gcdall+=np.bincount(g,minlength=129)
        a=np.digitize(norm,[255.75,256.25]);peak=np.abs(raw).max(1)
        shape=3*np.digitize(peak,[70,90])+np.digitize((raw==0).sum(1),[2,5])
        sl=slice(start,start+len(raw));sig[sl]=np.where(ok,9*a+shape,-1);amp[sl]=norm;env[sl]=np.where(ok,shape,-1)
        bad=np.flatnonzero(ok&~literal)
        if len(bad):
            # Resolve scale from integer coordinates within the int8 range; a
            # direction may have several integer multiples. Choose the norm nearest 256.
            for j in bad:
                q=direction[j].astype('f8');q/=np.abs(q).max();sc=np.arange(1,129,dtype='f8')
                rr=np.rint(q[None,:]*sc[:,None]);valid=(np.max(abs(q[None,:]*sc[:,None]-rr),axis=1)<2e-5)&(rr.max(1)<=127)&(rr.min(1)>=-128)
                vv=rr[valid];resolved=vv[np.argmin(abs(np.linalg.norm(vv,axis=1)-256))]
                first_fail.append(start+j);proper.append(bool(np.array_equal(raw[j],resolved)))
    np.savez(WORK/'signatures.npz',joint=sig,amp=amp,envelope=env)
    hrow=idx[idx>=0];hist_amp=amp[hrow];valid=hist_amp>0;history=hrow[valid];used=np.unique(history)
    unresolved=np.asarray(first_fail,'i4')[~np.asarray(proper,bool)]
    def dist(a):return np.quantile(a,[0,.01,.1,.5,.9,.99,1.]).tolist()
    phys={}
    validpos=idx>=0;validpos[validpos]=amp[idx[validpos]]>0
    valididx=idx[validpos];typ=keep['type'][validpos]
    for type_ in np.unique(typ):
        m=typ==type_; vals=amp[valididx[m]]
        phys[str(int(type_))]=dict(events=int(m.sum()),amplitude_quantiles=dist(vals),
          fraction_low=float((vals<255.75).mean()),fraction_high=float((vals>=256.25).mean()))
    out=dict(feeds=len(h),history_events=int(h.sum()),missing_index=int((idx[np.arange(256)<h[:,None]]<0).sum()),
       zero_vectors_with_known_index=int((~valid).sum()),nonzero_history_events=len(history),distinct_nonzero_history_indices=len(used),
       all_table_rows=len(table),gcd_counts_including_zero={str(j):int(k) for j,k in enumerate(gcdall) if k},
       all_nonzero_rows_failed_fixed_round=len(first_fail),all_nonzero_rows_failed_integer_decoder=int(len(unresolved)),
       history_distinct_failed_fixed_round=int((~exact_all[used]).sum()),history_events_failed_fixed_round=int((~exact_all[history]).sum()),
       history_distinct_failed_integer_decoder=int(np.isin(used,unresolved).sum()),
       history_events_failed_integer_decoder=int(np.isin(history,unresolved).sum()),norm_quantiles=dist(amp[history]),by_event_type=phys)
    save('raw-audit',out);print({k:v for k,v in out.items() if k not in ('by_event_type','gcd_counts_including_zero')},flush=True)
if __name__=='__main__':main()
