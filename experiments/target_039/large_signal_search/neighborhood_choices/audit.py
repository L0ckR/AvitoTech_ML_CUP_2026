"""Independent matched-anchor and organic-window replay from sampled source donor and query snapshots."""
import json
import numpy as np
import polars as pl
from .pack import HERE,WORK,SHARED,EXACT,FILES,VFILES,H,Codebook,TRAIN


def main():
    ni=np.fromfile(WORK/'neighbors.bin','i4').reshape(-1,6)
    query=pl.read_parquet(SHARED/'query.parquet',columns=['q','wave','feed_id','item_id','node'])
    roster=pl.read_parquet(EXACT/'queries.parquet').sort('q');donors=pl.read_parquet(SHARED/'donors.parquet').sort('doc')
    rng=np.random.default_rng(6136913)
    pop=np.unique(ni[:,0]);which=roster['wave'].to_numpy()[pop];ids=np.r_[rng.choice(pop[which=='h'],5,replace=False),rng.choice(pop[which=='v'],5,replace=False)]
    keys=roster['feed_id'].to_numpy()[ids];pick=ni[np.isin(ni[:,0],ids)]
    docs=np.unique(pick[:,2]);dk=donors['feed_id'].to_numpy()[docs]
    def raw(files,keys):
        return pl.scan_parquet(files).select('feed_id','user_id',H[0],H[1],H[2]).filter(pl.col('feed_id').is_in(keys)).collect()
    db=raw(FILES,dk);lookup={v:j for j,v in enumerate(db['feed_id'].to_list())};real={}
    for file,w in [(FILES,'h'),(VFILES,'v')]:
        kk=keys[roster['wave'].to_numpy()[ids]==w]
        for a,uid,h,_,_ in raw(file,kk).iter_rows():real[a]=(uid,set(h)-{0})
    tab=np.load(EXACT/'terms.npy');vec=Codebook(TRAIN);out=np.memmap(WORK/'scores.bin',dtype='f4',mode='r').reshape(len(query),22)
    times=donors['timestamp'].to_numpy();qt=roster['timestamp'].to_numpy();subjects=0;links=0;used=0;maxerr=0;max_window=0
    qq=query['q'].to_numpy();items=query['item_id'].to_numpy();qnode=query['node'].to_numpy()
    for q in ids:
        q=int(q);feed=int(roster['feed_id'][q]);qid,hh=real[feed];qqmask=qq==q;withheld=set(items[qqmask])|hh
        donated=np.zeros((2,2,54*64),'f8');count=0
        rr=pick[pick[:,0]==q]
        for pair in rr.reshape(-1,2,6):
            if not pair[0,4]==pair[1,4]:raise AssertionError('single control does not share primary anchor')
            raw_rows=[];width=16
            for z in pair:
                a=lookup[int(donors['feed_id'][int(z[2])])];_,ou,hi,ix,cat=db.row(a);hi=np.asarray(hi);ix=np.asarray(ix);cat=np.asarray(cat)
                shared=(set(hi)-{0})&hh;orig=np.flatnonzero(np.isin(hi,np.array(list(shared))))
                assert len(shared)==z[5] and int(tab[z[4]]) in shared and orig.min()==z[3] and ou!=qid and times[z[2]]<qt[q]
                nodes=vec.nodes(ix,cat);raw_rows.append((hi,nodes));width=min(width,z[3],len(hi)-1-z[3]);links+=1
            rows=[]
            for z,(hi,nodes) in zip(pair,raw_rows):
                sides=[]
                for step in [-1,1]:
                    at=z[3]+np.arange(1,width+1)*step;keep=[];seen=set()
                    for loc in at:
                        item=hi[loc];node=nodes[loc]
                        if item>0 and item not in withheld and item not in seen and node>=0:
                            keep.append(node);seen.add(item)
                    sides.append(keep)
                rows.append(sides)
            if all(len(v)>0 for arm in rows for v in arm):
                count+=1
                for arm,block in enumerate(rows):
                    for side,topics in enumerate(block):np.add.at(donated[arm,side],topics,1/len(topics))
        used+=count;subjects+=1;check=out[qqmask];assert (check[:,0]==count).all();max_window=max(max_window,len(rr)//2)
        nodes=qnode[qqmask]
        for arm in [0,1]:
            for side in [0,1]:
                expect=np.where(nodes>=0,donated[arm,side,nodes.clip(0)]/max(count,1),0);actual=check[:,4+arm*3+side]
                maxerr=max(maxerr,float(np.max(np.abs(expect-actual))))
    assert maxerr<1e-5
    report=dict(queries=subjects,sampled_donor_records=links,paired_donors_with_usable_matched_windows=used,max_pairs_per_query=max_window,maximum_error=maxerr)
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report)

if __name__=='__main__':main()
