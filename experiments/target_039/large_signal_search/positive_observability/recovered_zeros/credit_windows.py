"""Locate recorded zero-labeled items relative to recorded positives from the same menu."""
import json

import numpy as np

from .census import COLUMNS, HERE, WORK


def main():
    rows = np.load(WORK/'recovered-zeros'/'occurrences.npy', mmap_mode='r')
    col = {name:i for i,name in enumerate(COLUMNS)}
    time = col['event_slot']
    _, index = np.unique(rows[:,col['feed']],return_index=True)
    edges = np.r_[np.sort(index),len(rows)]
    assert edges[0] == 0
    output = []
    for a, b in zip(edges[:-1], edges[1:]):
        block = rows[a:b]
        y = block[:,col['target']]
        zeros = block[y == 0]
        if not len(zeros):
            continue
        assert (block[:,col['feed']]==block[0,col['feed']]).all()
        pos = block[y == 1]
        # Rank 0 is the most recent event in the next snapshot.
        for row in zeros:
            pos_like = pos[(pos[:,col['event_type']] == row[col['event_type']]) &
                           (pos[:,col['event_source']] == row[col['event_source']])]
            def relation(sub):
                if len(sub)==0:
                    return 0
                if row[time] < sub[:,time].min():
                    return 1
                if row[time] > sub[:,time].max():
                    return 2
                assert not np.any(sub[:,time]==row[time])
                return 3
            output.append((row[col['split']],row[col['strict']],row[col['gap']],
                           row[col['event_type']],row[col['event_source']],relation(pos),relation(pos_like)))
    vals = np.asarray(output)
    assert len(vals) == (rows[:,col['target']]==0).sum()
    result = {'temporal_relations':['no observed positive','later than every observed positive',
                                   'earlier than every observed positive','between observed positives']}
    for name,mask in [('strict',vals[:,1]==1),('anchor16',np.ones(len(vals),bool))]:
        result[name] = {}
        for split, sides in [('early_source',vals[:,0]==1),('unseen_late_source',vals[:,0]==2)]:
            vv = vals[mask & sides]
            rr = rows[(rows[:,col['split']]==(1 if split=='early_source' else 2)) &
                      ((rows[:,col['strict']]==1) if name=='strict' else True)]
            panel = {}
            for window,condition in [('all',np.ones(len(vv),bool)),('within_hour',vv[:,2]<=3600),
                                     ('within_day',vv[:,2]<=86400),('type1_source1',(vv[:,3]==1)&(vv[:,4]==1))]:
                sub = vv[condition]
                panel[window] = dict(zero_witnesses=len(sub),
                    against_any_positive=np.bincount(sub[:,5],minlength=4).tolist(),
                    against_same_event_type_source=np.bincount(sub[:,6],minlength=4).tolist())
            source = {}
            for code in np.unique(rr[:,col['event_source']]):
                m = rr[:,col['event_source']]==code
                source[str(code)] = dict(witnesses=int(m.sum()),recorded_source_positives=int(rr[m,col['target']].sum()))
            panel['source_counts'] = source
            result[name][split] = panel
    (HERE/'credit-windows.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
