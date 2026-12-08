"""Protected full-NDCG test and independent per-candidate label-informed ceilings."""
import json
import numpy as np

from .stage import WORK,HERE,load,save
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END,TUNE_END,components,assess,compare,official_scorer
from ...revealed_anchor_choice.attributes.evaluate import fit_slate


def raw(tag,name,n,mu):
    with np.load(WORK/(tag+'-'+name+'.npz')) as arc:
        rows=arc['rows'];z=arc['values'].astype('f8')
    support=np.zeros((n,5),bool)
    support[rows,0]=z[:,0]>0;support[rows,1]=z[:,2]>0
    support[rows,2]=z[:,3]>0;support[rows,3]=z[:,2]>z[:,3]
    # Sharp range under every possible reassignment of A's fixed number of
    # successes among its donors, without moving a single co-visit link.
    support[rows,4]=np.minimum(z[:,2],z[:,1])>np.maximum(0,z[:,2]-(z[:,0]-z[:,1]))
    x=np.zeros((n,6),'f8')
    # Item-only prior gets two pseudo-buyers at the whole bank return rate;
    # matched excess gets two neutral pseudo-buyers at that item-specific prior.
    mi=(z[:,1]+2*mu)/(z[:,0]+2);mg=(z[:,5]+2*mu)/(z[:,0]+2)
    val=np.column_stack([np.log1p(z[:,0]),mi-mu,np.log1p(z[:,2]),(z[:,3]-z[:,2]*mi)/(z[:,2]+2),
                         (z[:,4]-z[:,2]*mi)/(z[:,2]+2),(z[:,6]-z[:,2]*mg)/(z[:,2]+2)])
    x[rows]=val
    return x,support


def evaluate(name,d,b,fit,f,item,y,t,bankinfo):
    z,support=raw('val',name,len(b),bankinfo['positive_votes']/max(bankinfo['votes'],1))
    st,n=components(f);z-=np.repeat(np.add.reduceat(z,st,axis=0)/n[:,None],n,axis=0)
    unit=np.sqrt((np.add.reduceat(z**2,st,axis=0)[fit[st]]/n[fit[st],None]).mean(0));x=z/np.where(unit>1e-10,unit,1)
    arms=dict(item_only=[0,1],counts=[0,2],anchored_outcome=[3],full=[0,1,2,3],within_ID_sham=[0,1,2,4],across_ID_sham=[0,1,2,5])
    weights={a:fit_slate(f[fit],y[fit],b[fit],x[fit][:,ix]) for a,ix in arms.items()}
    pred={a:x[:,ix]@weights[a] for a,ix in arms.items()}
    pred['within_ID_same_dose']=x[:,arms['within_ID_sham']]@weights['full']
    pred['across_ID_same_dose']=x[:,arms['across_ID_sham']]@weights['full']
    cal=d['prior'];grid=(0.,.25,.5,1.)
    def val(k,h,mask):return (b[mask]+h*pred[k][mask]).astype('f4')
    dose={}
    for k in arms:
        curve=[assess(val(k,h,cal),f[cal],item[cal],y[cal])['ndcg'].mean() for h in grid]
        dose[k]=grid[int(np.argmax(curve))]
    for a in ('within_ID_same_dose','across_ID_same_dose'):dose[a]=dose['full']
    out={};judge=official_scorer()
    for k,m in dict(fit=fit,cal=cal,early=(t>FIT_END)&(t<=TUNE_END),late=t>TUNE_END).items():
        ff,ii,yy=f[m],item[m],y[m];g,sz=components(ff)
        base=assess(b[m].astype('f4'),ff,ii,yy,judge)
        ranks={a:base if h==0 else assess(val(a,h,m),ff,ii,yy,judge) for a,h in dose.items()}
        cover={}
        for a,mask in zip(('item_only','with_shared_anchor','anchor_with_donor_win','anchor_with_donor_skip','anchor_can_change_under_any_exact_ID_sham'),support[m].T):
            can_raise=50*((yy>0)&mask);can_lower=50*((yy==0)&mask)
            strictly=assess((b[m]+can_raise-can_lower).astype('f4'),ff,ii,yy,judge)
            upper=assess((b[m]+can_raise).astype('f4'),ff,ii,yy)
            cover[a]=dict(candidate_rows=int(mask.sum()),positive_rows=int((mask&(yy>0)).sum()),
                feeds=int(np.maximum.reduceat(mask,g).sum()),deep_positives=int((mask&(yy>0)&(base['rank']>30)).sum()),
                leaky_ceiling_free_signed=compare(strictly,base,yy)['delta'],leaky_ceiling_positives_raise_only=compare(upper,base,yy)['delta'])
        out[k]=dict(feeds=len(g),rows=len(yy),positives=int(yy.sum()),base_ndcg=float(base['ndcg'].mean()),coverage=cover,
                    exact_vs_item_only=compare(ranks['full'],ranks['item_only'],yy),exact_vs_within_ID=compare(ranks['full'],ranks['within_ID_same_dose'],yy),
                    models={a:dict(ndcg=float(r['ndcg'].mean()),**compare(r,base,yy)) for a,r in ranks.items()})
    return dict(signed_coefficients={k:v.tolist() for k,v in weights.items()},fit_RMS=unit.tolist(),doses=dose,waves=out)


def main():
    d,b,fit,_=make_baseline();b=b.astype('f8')
    f,i,y,t=[d[k] for k in ('f','i','y','t')];v=load('val');np.testing.assert_array_equal(f,v['feed']);np.testing.assert_array_equal(i,v['item'])
    info=json.loads((HERE/'coverage.json').read_text())['banks']
    out={name:evaluate(name,d,b,fit,f,i,y,t,bk) for name,bk in info.items()}
    save('official.json',out)
    for name,mod in out.items():
        print(name,mod['doses'],{k:(v['coverage']['with_shared_anchor'],v['models']['full']['delta']) for k,v in mod['waves'].items()},flush=True)


if __name__=='__main__':main()
