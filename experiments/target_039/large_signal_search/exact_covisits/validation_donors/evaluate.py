"""Evaluate a strictly causal extra bank over the actual archived Public replica and matched controls."""
import json
import numpy as np
import polars as pl
from .stage import WORK,HERE,ARCHIVE,save
from ..release.features import OUT
from ..recent.data import WORK as RECENT
from ..recent.release import HERE as RELEASE
from ...metric_calibrated_training.policy.method import segment_indices
from ...target_guided_updates.evaluate import assess,compare,official_scorer

ARMS=('val','train','sham');GRID=[0.,.5,1.,2.,4.]


def inputs(split,name='fixed'):
    q=dict(np.load(WORK/(split+'-query.npz')));idx=0 if name=='fixed' else 1
    flags={k:np.load(WORK/(split+'-'+k+'.npy'),mmap_mode='r')[:,idx]>=0 for k in ARMS}
    prior=[]
    for folder,col in [(OUT[split],'any_witness'),(RECENT/split,'recent')]:
        table=pl.read_parquet(folder/'witness.parquet')
        np.testing.assert_array_equal(table['feed_id'].to_numpy(),np.repeat(q['f'],np.diff(q['ip'])))
        np.testing.assert_array_equal(table['item_id'].to_numpy(),q['items'])
        prior.append(table[col].to_numpy().astype(bool))
    return flags,prior[0]|prior[1]


def main():
    d=dict(np.load(ARCHIVE));f,i,b,y,off=(d[k] for k in ('f','i','b','y','off'));sz=np.diff(off)
    judge=official_scorer();proof=json.loads((RELEASE/'submission.json').read_text())['calibration']
    standard=proof['coef'][2]/proof['scale'][1]
    pools={p:segment_indices(off,np.flatnonzero(d[p])) for p in ('cal','early','late')}
    refs={p:assess(b[r],f[r],i[r],y[r],judge) for p,(r,o) in pools.items()};out={'reference_coefficient':float(standard),'grid':GRID}
    for name in ('fixed','rolling'):
        fl,old=inputs('val',name);tt,oldtest=inputs('test',name)
        def evaluate(p,mask,w):
            rr=pools[p][0];s=(b[rr].astype('f8')+standard*w*mask[rr]).astype('f4')
            return assess(s,f[rr],i[rr],y[rr])
        gain={k:[float((evaluate('cal',fl[k],a)['ndcg']-refs['cal']['ndcg']).mean()) for a in GRID] for k in ARMS}
        selected=GRID[int(np.argmax(gain['val']))];details={}
        for p,(rr,sp) in pools.items():
            result={'ndcg_baseline':float(refs[p]['ndcg'].mean()),'coverage':{},'available_oracle':{}}
            for k,witness in fl.items():
                mask=witness[rr];novel=mask&~old[rr]
                result['coverage'][k]=dict(rows=len(rr),supported=int(mask.sum()),supported_feeds=int(np.maximum.reduceat(mask,sp[:-1]).sum()),
                    positive=int(y[rr][mask].sum()),total_positives=int(y[rr].sum()),new=int(novel.sum()),new_positives=int(y[rr][novel].sum()),
                    new_feeds=int(np.maximum.reduceat(novel,sp[:-1]).sum()))
                def oracle(feature):
                    s=b[rr].astype('f8').copy();s[feature&(y[rr]>0)]+=100.;s[feature&(y[rr]==0)]-=100.
                    ideal=assess(s,f[rr],i[rr],y[rr])
                    return compare(ideal,refs[p],y[rr])
                result['available_oracle'][k]={'all_supported':oracle(mask),'previously_uncovered':oracle(novel)}
            for tag,w in [('selected',selected),('archived',1.),('archived_new_only',1.)]:
                arms={k:evaluate(p,m if tag!='archived_new_only' else m&~old,w) for k,m in fl.items()}
                totals={k:dict(ndcg=float(a['ndcg'].mean()),**compare(a,refs[p],y[rr])) for k,a in arms.items()}
                for ctl in ('train','sham'):totals['val_minus_'+ctl]=compare(arms['val'],arms[ctl],y[rr])
                result[tag]=totals
            details[p]=result
        out[name]=dict(selected_multiplier=selected,cal_deltas=gain,waves=details,
            test={k:{'total':len(mask),'covered':int(mask.sum()),'new':int(np.sum(mask&~oldtest))} for k,mask in tt.items()})
        print(name,selected,[(p,round(details[p]['selected']['val']['delta'],7),round(details[p]['archived']['val']['delta'],7),
                               details[p]['coverage']['val']['positive']) for p in ('early','late')],flush=True)
    save('evaluation',out)

if __name__=='__main__':main()
