"""Publish native training and held-out validation indices in declared coordinate systems."""
import json
import numpy as np
from ..dec04_shift import sample
from ..fdx_pilot.adapt import temporal_split
from .select import OUT, buyer_fold, sha

def main():
    roster=np.load(sample.DETECTOR)['roster']
    covis=np.load(OUT.parent/'dec04_bounded_covis/train-roster.npz')['ids']
    np.testing.assert_array_equal(covis,roster)
    val,eligible,_=temporal_split()
    fold=buyer_fold(val['user_id'].to_numpy(),val['feed_id'].to_numpy(),2)
    full=np.full(len(val),-1,'i1')
    full[eligible]=fold[eligible]
    payload={'val_selector':full,'val_eligible_absolute':eligible}
    with np.load(OUT/'arms.npz') as arms:
        for name,ids in arms.items():
            pos=np.searchsorted(roster,ids)
            np.testing.assert_array_equal(roster[pos],ids)
            payload['train_absolute_'+name]=ids
            payload['train_roster_offset_'+name]=pos
    np.savez(OUT/'native-inputs.npz',**payload)
    desc={'source_arms':'Exactly 24576 training slates per key. All arrays are sorted.',
          'train_absolute_KEY':'Zero-based global row number (fidx) of the slate in the full train feeds.parquet.',
          'train_roster_offset_KEY':'Zero-based offset into the sorted 630241-slate panel roster, also into dec04_bounded_covis/train-roster.npz.ids.',
          'val_eligible_absolute':'7492 zero-based fidx in val, sorted.',
          'val_selector':'One value per full val slate, in canonical fidx order. -1: use full selector. 0/1: use corresponding align-fold0/1 or joint-fold0/1. Controls have no validation-dependent donor selection.',
          'val_count':len(val),'val_counts':{str(k):int((full==k).sum()) for k in (-1,0,1)},
          'roster_sha256':sha(roster),'eligible_sha256':sha(eligible)}
    (OUT/'native-inputs.json').write_text(json.dumps(desc,indent=2)+'\n')

if __name__=='__main__':main()
