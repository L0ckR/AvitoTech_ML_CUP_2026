"""Bound and measure reorderings confined to low-support listings of the same category."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from .. import evaluate as run, features as ft
from ...retrieved_history_ranker import evaluate as ev,seed_pool
from ...retrieved_history_ranker.weight_average.category_blend import input as parents
from ...retrieved_history_ranker.weight_average.segment_gap.causal_gate.gate import gate_mask

HERE=Path(__file__).resolve().parent


class Slots:
    def __init__(self,d,base,cat,mask):
        self.base=base;self.i=d['i'];self.f=d['f'];self.cat=cat;self.mask=mask
        self.idx=np.flatnonzero(mask);self.z=ev.standardized(base,d['off']);self.order=self.rows_for(base)

    def rows_for(self,value):
        r=self.idx
        return r[np.lexsort((self.i[r],-self.base[r],-value[r],self.cat[r],self.f[r]))]

    def rank(self,delta,weight):
        if weight==0:return self.base
        target=self.rows_for(self.z+weight*delta);out=self.base.copy();out[target]=self.base[self.order]
        return out

    def oracle(self,y):
        out=self.base.copy();out[self.rows_for(y.astype('f8'))]=self.base[self.order]
        return out


def sample(d,arr):
    return ev.assess(arr,d['f'],d['i'],d['y'],ev.official_scorer())


def measure():
    fit=run.parents.read(ft.HERE/'fit.json')['models']; x=ft.transform('val');coeff={a:run.correction(x,a,m) for a,m in fit.items()}
    d,kernel,_,swa,cats=parents.load_val();cal,ck,_,cs,cc=parents.load_cal();keys,off=seed_pool.canonical('val');eligible,receipt=gate_mask('val',keys)
    cidx=np.repeat(d['cal'],np.diff(off));np.testing.assert_array_equal(cats[cidx],cc); frozen={}
    for name,base in [('public',ck),('swa512',cs)]:
        slots=Slots(cal,base,cc,eligible[cidx]);curve=[sample(cal,slots.rank(coeff['real'][cidx],w))['summary']['ndcg'] for w in run.GRID]
        frozen[name]=dict(weight=run.GRID[int(np.argmax(curve))],calibration_ndcg=curve)
    ev.write_report(HERE/'selection.json',dict(grid=run.GRID,selection=frozen,gating=receipt,protocol_sha=ev.sha(HERE/'protocol.md')))
    results={}
    for name,base in [('public',kernel),('swa512',swa)]:
        rows={}; weight=frozen[name]['weight']
        for wave in ('early','late'):
            idx=np.repeat(d[wave],np.diff(off));block={k:d[k][idx] for k in ('f','i','y')};block['off']=run.starts(block['f']);mask=eligible[idx]
            slots=Slots(block,base[idx],cats[idx],mask);info={k:sample(block,slots.rank(v[idx],weight)) for k,v in coeff.items()}
            ref=sample(block,base[idx]);oracle=sample(block,slots.oracle(block['y']));y=block['y'];obs=info['real']
            rows[wave]=dict(feeds=int(d[wave].sum()),eligible_rows=int(mask.sum()),eligible_positives=int(y[mask].sum()),parent=ref['summary']['ndcg'],
                       oracle=ev.compare(oracle,ref,y), NDCG=obs['summary']['ndcg'],versus={k:ev.compare(obs,s,y) for k,s in dict(parent=ref,mean=info['mean'],rotated=info['rotated']).items()})
        results[name]=rows
    passed={n:min(a['delta'] for w in row.values() for a in w['versus'].values())>0 for n,row in results.items()}
    ev.write_report(HERE/'results.json',dict(waves=results,eligible=passed,selection=ev.sha(HERE/'selection.json')))
    for name,ok in passed.items():
        if not ok:continue
        dt,k,_,s,cat=parents.load_test();kt,_=seed_pool.canonical('test');mask,proof=gate_mask('test',kt)
        base={'public':k,'swa512':s}[name];out=Slots(dt,base,cat,mask).rank(run.correction(ft.transform('test'),'real',fit['real']),frozen[name]['weight'])
        np.testing.assert_array_equal(out[~mask].view('u4'),base[~mask].view('u4'))
        template=pl.read_parquet(ev.TEMPLATE);tab=template.with_columns(pl.Series('score',out[dt['template_order']]).cast(template.schema['score']));path=HERE/f'submission-rare-covariance-{name}.parquet'
        with TemporaryDirectory(dir=HERE) as temp:
            draft=Path(temp)/'out.parquet';tab.write_parquet(draft);roundtrip=pl.read_parquet(draft)
            if not roundtrip.equals(tab) or not roundtrip.select(ev.KEY).equals(template.select(ev.KEY)) or not np.isfinite(out).all():raise ValueError('Bad rare-slot test output')
            os.replace(draft,path)
        ev.write_report(HERE/f'release-{name}.json',dict(sha=ev.sha(path),rows=len(out),feeds=len(dt['off'])-1,mask=proof,public=None))
    print('Rare-slot oracle/achieved',{n:[(w['oracle']['delta'],w['versus']['parent']['delta']) for w in v.values()] for n,v in results.items()},passed,flush=True)


if __name__=='__main__':measure()
