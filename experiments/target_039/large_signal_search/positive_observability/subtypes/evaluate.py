"""Signed calibration of a frozen positive-observability score on complete randomized slates."""
import numpy as np
import polars as pl
from .data import WORK,write
from ...input_information.sequence_negatives.choice_pilot.data import ARCHIVE,WORK as VWORK
from ...metric_calibrated_training.policy.method import segment_indices
from ...target_guided_updates.evaluate import assess,compare,official_scorer

GRID=[0.,1/32,-1/32,1/16,-1/16,1/8,-1/8,1/4,-1/4]


def main(work=WORK,writer=write):
    d=dict(np.load(ARCHIVE));f,i,b,y,off=[d[k] for k in ('f','i','b','y','off')]
    keys=pl.read_parquet(VWORK/'val-keys.parquet')
    np.testing.assert_array_equal(f,keys['feed_id'].to_numpy());np.testing.assert_array_equal(i,keys['item_id'].to_numpy())
    sizes=np.diff(off)
    def centered(s):
        ss=s.astype('f8');mean=np.add.reduceat(ss,off[:-1])/sizes
        return ss-np.repeat(mean,sizes)
    x={arm:centered(np.load(work/f'val-{arm}.npy')) for arm in ('real','sham','item')}
    x['real_minus_sham']=x['real']-x['sham']
    x['real_minus_item']=x['real']-x['item']
    base=centered(b)
    pools={tag:segment_indices(off,np.flatnonzero(d[tag])) for tag in ('fit','cal','early','late')}
    rows,fo=pools['fit'];sz=np.diff(fo);w=1./(len(sz)*np.repeat(sz,sz))
    basevar=w@(base[rows]**2);slope={k:float((w*base[rows])@v[rows]/basevar) for k,v in x.items()}
    resid={k:v-slope[k]*base for k,v in x.items()}
    realrms=float(np.sqrt(w@(resid['real'][rows]**2)));common=np.sqrt(basevar)/realrms
    correction={k:common*z for k,z in resid.items()}
    judge=official_scorer()
    def assess_arm(rows,s,a,verify=False):
        return assess((b[rows].astype('f8')+a*s[rows]).astype('f4'),f[rows],i[rows],y[rows],judge if verify else None)
    cal=pools['cal'][0];ref=assess_arm(cal,base,0)
    out={'grid':GRID,'base_rms':float(np.sqrt(basevar)),'real_source_resid_rms':realrms,'common_scale':float(common),
         'slopes':slope,'coverage':{tag:{'feeds':len(o)-1,'items':len(r),'positive_rows':int(y[r].sum())} for tag,(r,o) in pools.items()},
         'calibration':{},'waves':{}}
    for k,s in correction.items():
        values=[float((assess_arm(cal,s,a)['ndcg']-ref['ndcg']).mean()) for a in GRID]
        out['calibration'][k]={'grid_deltas':values,'weight':GRID[int(np.argmax(values))]}
    for tag in ('early','late'):
        r,go=pools[tag];yy=y[r];ref=assess_arm(r,base,0,True)
        wave={'base_ndcg':float(ref['ndcg'].mean()),'arms':{},'paired_controls':{}}
        for arm,s in correction.items():
            wave['arms'][arm]={}
            for t,a in [('selected',out['calibration'][arm]['weight']),('positive_eighth',.125),('negative_eighth',-.125)]:
                nv=assess_arm(r,s,a,verify=(arm=='real' and t=='selected'))
                wave['arms'][arm][t]=dict(weight=a,ndcg=float(nv['ndcg'].mean()),**compare(nv,ref,yy))
        for ctl in ('sham','item'):
            wave['paired_controls'][ctl]={}
            for t,a in [('real_selected_equal',out['calibration']['real']['weight']),('positive_eighth',.125),('negative_eighth',-.125)]:
                first=assess_arm(r,correction['real'],a);other=assess_arm(r,correction[ctl],a)
                wave['paired_controls'][ctl][t]=dict(weight=a,**compare(first,other,yy))
        out['waves'][tag]=wave
        print(tag,[(k,v['selected']['weight'],round(v['selected']['delta'],7)) for k,v in wave['arms'].items()],flush=True)
    writer('ranking',out)


if __name__=='__main__':main()
