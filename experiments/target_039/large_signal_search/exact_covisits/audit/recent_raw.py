"""Validate new-only edges and current-owner exclusion from full raw user histories in both banks."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..data import FILES,VFILES,SHARED,HIST
from .recent_roster import TEST,LOCAL,HERE
from ...choice_expert.evaluate import FIT_END

RECENT=Path('/tmp/avito-recent-witness')
OLD={'val':Path('/tmp/avito-exact-validation-replay'),'test':Path('/tmp/avito-exact-test')}

def main():
    rng=np.random.default_rng(969311)
    recent=pl.read_parquet(RECENT/'donors.parquet').sort('user_id');old=pl.read_parquet(SHARED/'donors.parquet')
    all_latest=pl.read_parquet(LOCAL/'all_latest.parquet')
    assert all_latest.unique('user_id',keep='first',maintain_order=True).equals(recent.select(all_latest.columns))
    picked=[]
    for split,files in [('val',VFILES),('test',TEST)]:
        roster=pl.scan_parquet(files).select('feed_id','user_id','timestamp',pl.col('item_id').list.len().alias('n')).collect().sort('feed_id')
        new=pl.read_parquet(RECENT/split/'witness.parquet');prior=pl.read_parquet(OLD[split]/'witness.parquet')
        assert new.select('feed_id','item_id').equals(prior.select('feed_id','item_id'))
        actual=new['recent'].to_numpy();oldflag=prior['any_witness'].to_numpy()
        flags=np.fromfile(RECENT/split/'flags.bin',dtype='u1').reshape(-1,2)
        n=roster['n'].to_numpy();fi=np.repeat(np.arange(len(n)),n);u=np.repeat(roster['user_id'].to_numpy(),n)
        if split=='val':
            labs=pl.scan_parquet(files).select('feed_id','item_id','target').explode('item_id','target').sort('feed_id','item_id').collect()
            assert labs.select('feed_id','item_id').equals(new.select('feed_id','item_id'));positive=labs['target'].to_numpy()>0
        else: positive=np.zeros(len(fi),bool)
        eligible=np.repeat(roster['timestamp'].to_numpy()>FIT_END,n)
        choices=[('new_only',actual&~oldflag&~positive),('both',actual&oldflag&~positive),('neither',~actual&~oldflag&~positive)]
        if split=='val':choices.extend([('new_only_positive',actual&~oldflag&positive),('neither_positive',~actual&~oldflag&positive)])
        else:choices.extend([('removed_self_only',(flags[:,1]==1)&~actual),('other_despite_own',actual&np.isin(u,recent['user_id'].to_numpy()))])
        used=set()
        for name,mask in choices:
            rows=np.flatnonzero(mask&eligible)
            if used:rows=np.setdiff1d(rows,np.array(list(used)))
            sel=rng.choice(rows,min(32,len(rows)),replace=False);used.update(sel.tolist())
            for j in sel.tolist():
                picked.append({'split':split,'stratum':name,'feed':int(new['feed_id'][j]),'uid':int(u[j]),'item':int(new['item_id'][j]),'old':int(oldflag[j]),'recent':int(actual[j]),'unblocked':int(flags[j,1])})
    query_hist={}
    for split,files in [('val',VFILES),('test',TEST)]:
        feeds=np.unique([r['feed'] for r in picked if r['split']==split])
        subset=pl.scan_parquet(files).select('feed_id',HIST).filter(pl.col('feed_id').is_in(feeds)).collect()
        query_hist.update({(split,feed):set(h)-{0} for feed,h in subset.iter_rows()})
    unique=np.unique([r['item'] for r in picked]);selected={i:[] for i in unique}
    for a,r in enumerate(picked):selected[r['item']].append((a,query_hist[r['split'],r['feed']]-{r['item']}))
    donors=[z['feed_id'].to_numpy() for z in (old,recent)]
    counts=np.zeros((len(picked),2,2),int)
    examples=[]
    for j,path in enumerate(FILES):
        obs=pl.scan_parquet(path).select('feed_id','user_id',HIST).filter(pl.col(HIST).list.eval(pl.element().is_in(unique)).list.any()).collect()
        if not len(obs):continue
        for bank,keys in enumerate(donors):
            hits=obs.filter(pl.col('feed_id').is_in(keys))
            for feed,uid,items in hits.iter_rows():
                seen=set(items)
                for it in seen.intersection(selected):
                    for a,profile in selected[it]:
                        common=profile.intersection(seen)
                        if not common:continue
                        row=picked[a];counts[a,bank,0]+=uid!=row['uid'];counts[a,bank,1]+=1
                        if bank and row['stratum'] in ['new_only','new_only_positive'] and uid!=row['uid'] and len(examples)<12:examples.append(dict(query=row['feed'],split=row['split'],item=row['item'],donor_feed=feed,shared_item=min(common)))
        if (j+1)%128==0:print(j+1,int(counts.sum()),flush=True)
    for a,r in enumerate(picked):
        assert r['old']==int(counts[a,0,0]>0) and r['recent']==int(counts[a,1,0]>0) and r['unblocked']==int(counts[a,1,1]>0),(r,counts[a])
    strata={}
    for row in picked:
        name=row['split']+'_'+row['stratum'];strata[name]=strata.get(name,0)+1
    report=dict(exact_roster_match=True,ids_tie_break='Minimum feed_id among latest tied timestamps',raw_shards=len(FILES),raw_query_rows=len(picked),distinct_items=len(unique),raw_old_vs_recent_own_excluded_and_recent_raw_mismatches=0,raw_recent_witnesses_summed=int(counts[:,1,0].sum()),strata=strata,examples=examples)
    (HERE/'recent-raw.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)

if __name__=='__main__':main()
