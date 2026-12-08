"""A broader treatment: the same newly introduced B with and without observed displacement of any older A."""
import numpy as np
import polars as pl
from .stage import WORK
from .evaluate import Bank,nearest_reassignment,source,evaluate,RIVALS
BASE=['age','exposures','last_three_days','fresh_offers','fresh_selection','fresh_verified_selection',
      'replaced_offers','fraction_replaced','fraction_high_cosine','fraction_many_anchors']
EXTRA=['increment_when_replacing','increment_when_high_cosine','increment_when_five_anchors']
FLAGS=['replaced_before','two_replacement_witnesses','replacement_selected','selected_among_fresh_entries',
       'nonzero_conditional','sensitive_to_sham','saw_with_and_without_replacement','different_outcomes_same_B']
class EntryBank(Bank):
    def __init__(self,events,end):
        self.end=end
        e=events.filter(pl.col('day')<=end)
        b=e['new'].to_numpy();self.ids,g=np.unique(b,return_inverse=True)
        uid=e['ix'].to_numpy();pos=e['pos'].to_numpy();dy=e['day'].to_numpy();y=e['y'].to_numpy().astype(float)
        m=e['replaced'].to_numpy();hi=e['high_sim'].to_numpy();anchors=e['many_anchors'].to_numpy()
        external=e['external'].to_numpy().astype(bool);k=len(self.ids)
        count=lambda mask,weight=None:np.bincount(g[mask],weights=weight,minlength=k)
        allrows=np.ones(len(g),bool);n=count(allrows);ny=count(allrows,y);mnum=count(m);my=count(m,y[m])
        self.generic=np.column_stack([np.log1p(n),ny/(3+n),count(external,y[external])/(3+count(external)),
                   np.log1p(mnum),mnum/(2+n),count(hi)/(2+n),count(anchors)/(2+n)]).astype('f4')
        p=nearest_reassignment(b,pos,dy,np.zeros(len(b),'i1'),uid,end)
        def additional(flags):
            out=[]
            for v in flags:
                nn=count(v);yy=count(v,y[v]);excess=yy-nn*ny/n
                out.append(excess/(3+nn))
            return np.column_stack(out).astype('f4')
        self.real=additional([m,hi,anchors]);self.sham=additional([m[p],hi[p],anchors[p]])
        self.flags=np.column_stack([mnum>0,mnum>=2,my>0,ny>0,(self.real!=0).any(1),(self.real!=self.sham).any(1),
                    (mnum>0)&(mnum<n),(mnum>0)&(mnum<n)&(ny>0)&(ny<n)])
        self.first=np.load(WORK/'first_day.npy',mmap_mode='r')
        self.pop_ids=np.load(RIVALS/'ids.npy',mmap_mode='r');self.pop=np.load(RIVALS/'count.npy',mmap_mode='r')
        self.audit=dict(end=end,all_fresh_new_entries=len(e),exact_new_items=k,replacement_entries=int(m.sum()),
            conditional_replacement_selections=int(my.sum()),with_and_without_replacement=int(((mnum>0)&(mnum<n)).sum()),
            different_B_outcomes_with_and_without=int(self.flags[:,7].sum()),
            permuted_between_buyers=int((p!=np.arange(len(p))).sum()),replacement_indicators_changed=int((m!=m[p]).sum()),
            changed_item_contrasts=int((self.real!=self.sham).any(1).sum()),old_and_new_bank_days=int(dy.max()))
if __name__=='__main__':
    e=pl.read_parquet(WORK/'entrants.parquet')
    co,w=source(e,EntryBank,'source-broad.json',BASE,EXTRA,'replacement','both_replacement_and_simple_entry')
    evaluate(e,co,w,EntryBank,'broad.json',FLAGS)
