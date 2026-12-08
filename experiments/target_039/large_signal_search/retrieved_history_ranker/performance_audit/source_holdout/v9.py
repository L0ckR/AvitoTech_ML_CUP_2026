"""Stage and reopen the same earlier train slates for source v9 without exposures or outcomes in its input."""
import json

import numpy as np
import torch

from . import compact as c
from ...v9_stream import data
from ..v9_cpu import sources
from ...train_collab import export as donor

XT=c.WORK/'v9-external.npz'
RECEIPT=c.HERE/'v9-inputs.json'


def populate(sh,d):
    pop=np.empty((len(sh.iid),8),'f4')
    start=0
    for part in np.unique(d['part']):
        mask=d['part']==part
        paths=donor.read_part(int(part))
        rows=np.concatenate([np.arange(first, first+size,dtype='i4') for first,size in
                              zip(d['row_start'][mask],d['size'][mask],strict=True)])
        pop[start:start+len(rows)]=paths[rows]
        start+=len(rows)
    if start!=len(pop) or not np.isfinite(pop).all() or np.any(pop<0):
        raise ValueError('Causal source donor selection failed')
    return pop


def stage():
    card=json.loads(c.RECEIPT.read_text())
    if RECEIPT.exists():
        old=json.loads(RECEIPT.read_text())
        if old['compact_sha']!=card['compact_sha'] or old['sha']!=c.ev.sha(XT):
            raise ValueError('A v9 feature binding changed')
        return
    with np.load(c.ROSTER) as a:r=dict(a)
    sh,_=c.read()
    local, table=c.history.compact_vectors(sh,c.train.vectors('train'))
    shape=data.layout(local,('hidx','hcat','htype','hsource'))
    ctx=data.context_columns('train',0,local,table,shape,None,False)
    cols=np.empty((len(sh.iid),28),'f2')
    cols[:,:8]=np.log1p(populate(sh,r))
    cols[:,8:]=ctx
    # Test a full feed against the existing staging entry point with native embedding IDs.
    test=card['parity']
    raw,native=data.prepare('train',test['part'],c.train.vectors('train'),'cpu')
    ref=native.xt[int(raw.offset[test['local']]):int(raw.offset[test['local']+1])].numpy()
    i=int(np.flatnonzero(sh.feed==test['feed'])[0])
    segment=cols[sh.offset[i]:sh.offset[i+1]]
    np.testing.assert_array_equal(segment.view('u2'),ref.view('u2'))
    c.save(XT,dict(xt=cols))
    c.ev.write_report(RECEIPT,dict(compact_sha=card['compact_sha'],sha=c.ev.sha(XT),bytes=XT.stat().st_size,
                                feeds=len(sh),candidates=len(sh.iid),fields=cols.shape[1],native_parity_feed=test['feed'],
                                native_score_input_value_mismatches=0,model_label_or_position_supplied=False))
    print('v9 inputs ready',cols.shape,flush=True)


def prepared():
    """An original SplitData for label-free/position-free evaluation of the complete holdout."""
    stage()
    sh,_=c.read()
    loc, table = c.history.compact_vectors(sh,c.train.vectors('train'))
    m,h,co,ho,hs,_=data.layout(loc,('hidx','hcat','htype','hsource'))
    _,source,_,_=sources()
    ds=source.SplitData.__new__(source.SplitData)
    ds.M_np,ds.H_np,ds.max_hist,ds.n_hist=m,h,256,len(hs['hidx'])
    ds.device=torch.device('cpu')
    ds.dom=ds.c_item=None
    ds.has_pos=ds.has_target=False
    with np.load(XT) as p:xt=p['xt']
    for k,v in dict(M=m,H=h,cand_off=co,hist_off=ho,c_emb=loc.idx,c_cat=loc.cat,c_f=loc.x,
            h_emb=hs['hidx'],h_cat=hs['hcat'],h_et=hs['htype'],h_es=hs['hsource'],
            user_emb=loc.user,user0=loc.uid==0,table=table,xt=xt).items():
        setattr(ds,k,torch.as_tensor(v))
    return sh,ds


def verify():
    sh,ds=prepared()
    proof=json.loads(c.RECEIPT.read_text())['parity']
    raw,native=data.prepare('train',proof['part'],c.train.vectors('train'),'cpu')
    current=ds.gather(np.flatnonzero(sh.feed==proof['feed']))
    reference=native.gather(np.array([proof['local']]))
    for key in ('y','pos','dom'):reference.pop(key,None)
    for key in ('ci','fidx'):
        current.pop(key)
        reference.pop(key)
    if current.keys()!=reference.keys():
        raise ValueError('Different source model input keys')
    for key in current:
        torch.testing.assert_close(current[key],reference[key],rtol=0,atol=0,msg=key)
    c.ev.write_report(c.HERE/'v9-parity.json',dict(feed=proof['feed'],source_fields=sorted(current),
        input_sha=c.ev.sha(XT),all_values_exact=True,position_or_label_present=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    stage()
    verify()
