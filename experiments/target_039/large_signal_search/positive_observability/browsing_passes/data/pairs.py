"""Chronological adjacency among witnessed same-slate listings and two conditional null orders."""
from pathlib import Path
import json
import os
import numpy as np
from ...data.stage import WORK as ORIGIN
from ...recovered_zeros.census import COLUMNS
from ....input_information.sequence_negatives.assess import hash64

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-browsing-passes')
NAMES=('real','sham','conditional_sham')


def write(name,value):
    p=HERE/(name+'.json');p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def save(path,**fields):
    tmp=path.with_name(path.stem+'-tmp.npz');np.savez(tmp,**fields);os.replace(tmp,path)


def name(arm,kind):
    return WORK/(('' if arm=='real' else arm.replace('_','-')+'-')+kind+'.npz')


def labelled_order(raw,arm):
    event=raw[:,12].copy()
    if arm=='real':return event
    # The multiset of past-item actions and every item's own metadata are fixed.
    # The conditional permutation additionally keeps code, category and label fixed at each time slot.
    cells=[raw[:,4]] if arm=='sham' else [raw[:,4],raw[:,6],raw[:,13],raw[:,14],raw[:,7]]
    h=hash64(raw[:,4].astype('u8')*np.uint64(2**32)+raw[:,5].astype('u8')+np.uint64(501137))
    source=np.lexsort((event,*cells[::-1]));dest=np.lexsort((h,*cells[::-1]))
    out=event.copy();out[dest]=event[source]
    if arm=='conditional_sham':
        for k in (6,7,13,14):np.testing.assert_array_equal(raw[dest,k],raw[source,k])
    return out


def make_pairs(raw,when):
    order=np.lexsort((-when,raw[:,4]))
    allow=np.flatnonzero(raw[order[:-1],4]==raw[order[1:],4])
    left=order[allow];right=order[allow+1]
    assert np.all(when[left]>when[right])
    old=raw[left];new=raw[right]
    out={k:old[:,j] for k,j in [('part',0),('menu',1),('feed',4),('uid',3),('t0',10),('gap',11),('split',16),('strict',15)]}
    for prefix,rows,times in [('left',old,when[left]),('right',new,when[right])]:
        for field,j in [('slot',2),('item',5),('position',8),('target',7),('type',13),('source',14),('cat',6)]:
            out[prefix+'_'+field]=rows[:,j]
        out[prefix+'_event_slot']=times
        out[prefix+'_actual_event_slot']=rows[:,12]
    return out


def report(p,scope):
    z={};forward=p['right_position']>p['left_position']
    for l,r in [(1,1),(1,0),(0,1),(0,0)]:
        m=scope&(p['left_target']==l)&(p['right_target']==r)
        out={}
        for key,k in [('projected',m),('adjacent_raw',m&(p['left_event_slot']-p['right_event_slot']==1)),
                      ('adjacent_raw_within10',m&(p['left_event_slot']-p['right_event_slot']==1)&(abs(p['right_position']-p['left_position'])<=10))]:
            out[key]=dict(pairs=int(k.sum()),forward=int((k&forward).sum()),equal=int((k&(p['right_position']==p['left_position'])).sum()),
                 feeds=len(np.unique(p['feed'][k])),buyers=len(np.unique(p['uid'][k])),
                 median_absolute_position_delta=float(np.median(abs(p['right_position'][k]-p['left_position'][k]))) if k.any() else None)
        z[str(l)+str(r)]=out
    return z


def main():
    WORK.mkdir(exist_ok=True)
    raw=np.load(ORIGIN/'recovered-zeros'/'occurrences.npy')
    data={}
    for arm in NAMES:
        when=labelled_order(raw,arm);p=make_pairs(raw,when);save(name(arm,'pairs'),**p)
        broad=np.ones(len(p['feed']),bool);out={'item_slots_changed':int((when!=raw[:,12]).sum()),'recovered_items':len(raw),'cases':{}}
        for tag,s in [('all',broad),('early',p['split']==1),('late',p['split']==2)]:
            for h,seconds in [('1h',3600),('24h',86400),('7d',604800),('all',2**31-1)]:
                out['cases'][tag+'_'+h]=report(p,s&(p['gap']<=seconds))
        out['cases']['strict_all']=report(p,p['strict']==1)
        data[arm]=out
        x=out['cases']['all_all']['11'];print(arm,x,flush=True)
    write('order',data)
if __name__=='__main__':main()
