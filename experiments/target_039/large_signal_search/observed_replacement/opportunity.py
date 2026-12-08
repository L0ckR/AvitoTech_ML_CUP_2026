"""Isolate the frequency of a structural substitution even when uptake of B was never observed."""
import json
import numpy as np
import polars as pl
from .stage import WORK
from .evaluate import source,evaluate
from .broad import EntryBank
BASE=['first_seen_age','exposures','last_three_days','fresh_offers','fresh_selection','fresh_verified_selection']
EXTRA=['number_replacing_older_ID','fraction_replacing','fraction_high_cosine','fraction_five_anchors']
FLAGS=['seen_as_entrant','two_entry_witnesses','prior_entrant_positive','also_replaced',
               'nonzero_structural_opportunity','affected_by_matched_placebo','seen_in_both_settings','different_outcomes_same_B']

def category_lookup():
    dest=WORK/'stable_category.npy'
    if dest.exists():return
    ids=np.load(WORK/'item_id.npy',mmap_mode='r');cats=np.load(WORK/'category_id.npy',mmap_mode='r')
    top=np.load(WORK/'first_day.npy',mmap_mode='r').shape[0]
    lut=np.full(top,255,'u1');bad=0
    for k in range(0,len(ids),2000000):
        seg=slice(k,k+2000000);lut[ids[seg]]=cats[seg].astype('u1')
    for k in range(0,len(ids),2000000):
        seg=slice(k,k+2000000);err=lut[ids[seg]]!=cats[seg].astype('u1')
        bad+=int(np.sum(err&(ids[seg]>0)))
    # If an ID changes category, exclude it from such exact matching rather than using a later category.
    if bad:
        conflict=np.zeros(top,bool)
        for k in range(0,len(ids),2000000):
            seg=slice(k,k+2000000);err=lut[ids[seg]]!=cats[seg].astype('u1')
            conflict[ids[seg][err]]=True
        lut[conflict]=255
    np.save(dest,lut)

class Opportunity(EntryBank):
    def __init__(self,e,end):
        super().__init__(e,end)
        N=len(self.ids);age=np.maximum(0,end+1-self.first[self.ids].astype('i4'))
        dp=np.searchsorted(self.pop_ids,self.ids).clip(max=len(self.pop_ids)-1);population=self.pop[dp,:end+1].sum(1)
        population[self.pop_ids[dp]!=self.ids]=0
        category=np.load(WORK/'stable_category.npy',mmap_mode='r')[self.ids]
        fresh=np.expm1(self.generic[:,0]).round().astype('i4')
        rate=self.generic[:,1]
        fresh_pos=(rate*(3+fresh)).round().astype('i4')
        last=np.log2(1+population).astype('i4').clip(0,17)
        exposure=np.digitize(fresh,[2,3,4,6,10,20,40,80])
        g=((((category.astype('i8')*18+age)*19+last)*9+exposure)*4+fresh_pos.clip(0,3))
        rng=np.random.default_rng(12886+end)
        ord=np.lexsort((rng.random(len(g)),g));s=g[ord]
        st=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1];n=np.diff(np.r_[st,len(g)])
        d=np.roll(ord,-1);d[st+n-1]=ord[st];perm=np.empty(N,'i4');perm[ord]=d
        assert np.array_equal(g[perm],g)
        structural=self.generic[:,3:].copy()
        self.real=structural
        self.sham=structural[perm]
        self.generic=self.generic[:,:3].copy()
        self.flags=np.column_stack([fresh>0,fresh>=2,fresh_pos>0,structural[:,0]>0,structural[:,0]>0,
                (self.real!=self.sham).any(1),self.flags[:,6],self.flags[:,7]])
        self.audit.update(exact_category_age_and_frequency_placebo=float((perm!=np.arange(N)).mean()),
            matched_quality=structural.shape[1],permuted_items_with_changed_structural_stats=int((self.real!=self.sham).any(1).sum()))
if __name__=='__main__':
    category_lookup()
    e=pl.read_parquet(WORK/'entrants.parquet')
    co,w=source(e,Opportunity,'source-opportunity.json',BASE,EXTRA,'entry','both_replacement_and_simple_entry')
    evaluate(e,co,w,Opportunity,'opportunity.json',FLAGS)
