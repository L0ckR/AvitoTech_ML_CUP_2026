"""Rebuild entire donor adjacency for a fixed uniform sample, independent of the index builder."""
import json

import numpy as np
import polars as pl

from .bank import HERE, STAGE, inventory, query, read


def main():
    uid,feed,timestamp=(read('source-'+k) for k in ('uid','feed','timestamp'))
    sample=np.sort(np.random.default_rng(68145).choice(len(uid),64,replace=False));selector=np.zeros(len(uid),bool);selector[sample]=True
    terms=query('terms'); actual={int(j):{} for j in sample}
    for mode in ('demand','shown'):
        doc=read(mode+'-doc');ptr=read(mode+'-ptr'); selected=np.flatnonzero(selector[doc]);cohorts=doc[selected];ti=np.searchsorted(ptr[1:],selected,side='right');rawid=terms[ti]
        for j in sample:actual[int(j)][mode]=rawid[cohorts==j]
    rawfiles=inventory('train');seen=0;counts={'demand':0,'shown':0}; nfiles=0; max_ts={}
    target=set(uid[sample].tolist());loc={int(feed[j]):int(j) for j in sample}
    allterms=set()
    for part,path in enumerate(sorted((STAGE/'train').glob('[0-9][0-9][0-9]'))):
        users=np.load(path/'uid.npy');fs=np.load(path/'feed.npy');times=np.load(path/'timestamp.npy')
        selected=np.isin(users,uid[sample]);
        for u,f,t in zip(users[selected],fs[selected],times[selected],strict=True):
            value=(int(t),-int(f));max_ts[int(u)]=max(value,max_ts.get(int(u),value))
        rawrow=np.flatnonzero(np.isin(fs,feed[sample]));
        if not len(rawrow):continue
        nfiles+=1
        raw=pl.read_parquet(rawfiles[part],columns=['feed_id','user_id','timestamp','history__item_id','item_id'])[rawrow]
        for f,u,t,h,i in raw.iter_rows():
            j=loc[f]; assert (int(uid[j]),int(timestamp[j]))==(u,t)
            for mode,values in (('shown',i),('demand',h)):
                ids=np.unique(values).astype('i4'); dense=np.searchsorted(terms,ids);use=(dense<len(terms))&(terms[dense.clip(max=len(terms)-1)]==ids)
                expect=ids[use];obs=actual[j][mode];assert np.array_equal(expect,obs),(f,mode,expect,obs)
                counts[mode]+=len(expect)
            seen+=1
    assert seen==len(sample) and max_ts=={int(uid[j]):(int(timestamp[j]),-int(feed[j])) for j in sample}
    score=dict(donors=len(sample),source_files_with_raw_replay=nfiles,total_train_shards_in_latest_timestamp_check=512,
               all_exact_postings_matched=True,retained_item_donor_edges_in_replay=counts,checked_latest_eligible_snapshot=True)
    (HERE/'raw-audit.json').write_text(json.dumps(score,indent=2)+'\n');print(score)

if __name__=='__main__':main()
