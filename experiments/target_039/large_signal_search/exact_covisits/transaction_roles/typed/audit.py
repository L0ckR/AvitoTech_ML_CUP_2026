"""Independent event-order and rank/category-constrained role permutation check from raw parquet."""
import numpy as np
import polars as pl
from .stage import HERE,WORK,H,FILES,VAL,save

MOD=(1<<64)-1


def mix(x):
    x=((x^(x>>30))*0xbf58476d1ce4e5b9)&MOD
    x=((x^(x>>27))*0x94d049bb133111eb)&MOD
    return x^(x>>31)


def marks(ff,event,anchor,candidate):
    ids,typ,src,cat=event
    alt=sorted(range(len(ids)),key=lambda j:(cat[j],int(j>=16)+int(j>=64),mix((ff*0xd6e8feb86659fd93+j+741911)&MOD)))
    groups={}
    for j in alt:groups.setdefault((cat[j],int(j>=16)+int(j>=64)),[]).append(j)
    pairs=np.array([256*t+s for t,s in zip(typ,src)],'i2')
    sham=np.empty_like(pairs)
    for g in groups.values():
        order=np.roll(g,-(len(g)//2));sham[g]=pairs[order]
        np.testing.assert_array_equal(np.sort(sham[g]),np.sort(pairs[g]))
    pa=ids.index(anchor);pc=ids.index(candidate) if candidate in ids else -1
    older=next((j for j in range(pa+1,len(ids)) if ids[j]>0 and ids[j]!=anchor),-1)
    newer=next((j for j in range(pa-1,-1,-1) if ids[j]>0 and ids[j]!=anchor),-1)
    at=lambda s,k: int(s[k]) if k>=0 else -1
    return [pa,pc,at(pairs,pa),at(pairs,pc),at(sham,pa),at(sham,pc),at(pairs,newer),at(sham,newer),
            at(pairs,older),at(sham,older),ids.count(anchor),ids.count(candidate)]


def main():
    ed=pl.read_parquet(WORK/'edges.parquet');dd=np.load(WORK/'donor-marks.npy',mmap_mode='r');qr=np.load(WORK/'recipient-marks.npy',mmap_mode='r')
    rbank=ed['bank'].to_numpy();rng=np.random.default_rng(240914);take=np.unique(np.concatenate([
        rng.choice(np.flatnonzero(mask),min(48,int(mask.sum())),replace=False)
        for mask in ((rbank==0),(rbank==1),(dd[:,0]>128)|(dd[:,1]>128),dd[:,10]>1,
                     dd[:,2]!=dd[:,4],qr[:,6]<0,(dd[:,0]-dd[:,1]==1)&(dd[:,2]==qr[:,2]))]))
    off=pl.read_parquet(WORK/'recipient.parquet',columns=['feed_id'])['feed_id'].to_numpy();sel=ed[take]
    donors=sel['source_feed'].unique().implode();targets=pl.Series(np.unique(off[sel['query'].to_numpy()])).implode()
    def get(paths,scope):
        df=pl.scan_parquet(paths).select('feed_id','user_id','timestamp',*H).filter(pl.col('feed_id').is_in(scope)).collect()
        return {row[0]:row[1:] for row in df.iter_rows()}
    drows=get(FILES,donors);qrows=get(str(VAL/'*.parquet'),targets)
    for j,row in zip(take,sel.iter_rows(named=True)):
        d=row['source_feed'];q=int(off[row['query']]);a=row['anchor'];c=row['candidate'];assert a!=c
        du,dt,*de=drows[d];qu,qt,*qe=qrows[q];assert du>0 and du!=qu and dt<qt
        np.testing.assert_array_equal(marks(d,de,a,c),dd[j]);np.testing.assert_array_equal(marks(q,qe,a,c),qr[j])
    report={}
    for k,n in enumerate(['old','recent']):
        mask=rbank==k;g=dd[:,0]-dd[:,1];stats={}
        for name,a,c,u,h in [('observed',dd[:,2],dd[:,3],qr[:,2],qr[:,6]),('donor_sham',dd[:,4],dd[:,5],qr[:,2],qr[:,6]),('recipient_sham',dd[:,2],dd[:,3],qr[:,4],qr[:,7])]:
            same=(u==a);close=(g>0)&(g<=12);dest=(c==h);new=h>=0
            eligible=mask&same&close&new;assert eligible.any()
            stats[name]=dict(anchor_full_pair_agreement=float(same[mask].mean()),candidate_same_type_source_as_donor_anchor=float((a[mask]==c[mask]).mean()),
                eligible_exact_anchor_short_forward_with_recipient_transition=int(eligible.sum()),
                candidate_agrees_with_recipient_followup_given_forward_12_and_anchor=float(dest[eligible].mean()),
                both_ends_agree_and_forward_fraction=float((same&dest&close&new)[mask].mean()))
        report[n]=stats
    save(HERE/'audit.json',dict(seed=240914,sampled_edges=len(take),raw_train_snapshots=len(drows),raw_official_feeds=len(qrows),
       mismatching_raw_marks_or_controls=0,checked_integers=24*len(take),raw_histogram_of_joint_roles_preserved_in_each_checked_group=True,role_agreement=report))
    print('AUDIT',len(take),len(drows),len(qrows),flush=True)


if __name__=='__main__':main()
