"""Apply only independently witnessed signals and run the competition's full NDCG."""
import json
import numpy as np
from ....sequential_transducer.context_readout.fit import make_baseline
from ....supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ....target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,official_scorer,components
from ...recent.evaluate import arrays
from .stage import WORK,HERE,ar

ARMS=('one','two','literal')
DOSE=(0,.5,1)

def write(name,value):
    (HERE/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def main():
    z=ar(WORK,'features')
    d,b,old,info=make_baseline()
    f,i,y,t,cal=(d[k] for k in ('f','i','y','t','prior'))
    keys,ob,rb=arrays('val')
    assert np.array_equal(f,keys['feed_id']) and np.array_equal(i,keys['item_id']) and len(f)==len(z)
    free=~(ob|rb|z[:,0].astype(bool))
    common=free&(z[:,1]>=2)&(z[:,2]>=2)
    support={'one':common,'two':common&(z[:,1]>=3),'literal':z[:,11]>0}
    raw={}; fit={}; signed={}
    for a,real,sham in [('one',5,6),('two',7,8),('literal',11,14)]:
        for name,col in [(a,real),(a+'_sham',sham)]:
            mask=support[a] if a!='literal' else True
            raw[name]=(z[:,col]*mask).astype('f8')
            signed[name]=float(target_fit(raw[name][old,None],b[old].astype('f8'),y[old],f[old])[0])
            fit[name]=max(0.,signed[name])
    judge=official_scorer()
    waves=dict(fit=old,prior=cal,early=(t>FIT_END)&(t<=TUNE_END),late=t>TUNE_END)
    assert [len(np.unique(f[m])) for m in waves.values()]==[5006,2524,2069,4811]
    def calc(m,term=0,official=False):
        score=(b[m].astype('f8')+term).astype('f4')
        return assess(score,f[m],i[m],y[m],judge if official else None)
    dose={};grid={}
    for k,v in raw.items():
        grid[k]=[float(calc(cal,fit[k]*alpha*v[cal])['ndcg'].mean()) for alpha in DOSE]
        dose[k]=DOSE[int(np.argmax(grid[k]))]
    write('frozen',dict(weights=fit,unconstrained=signed,doses=dose,prior_grid=grid,base_sha=info['prior_sha256']))
    out={}
    for wave,m in waves.items():
        yy=y[m]; ff=f[m]; bb=b[m].astype('f8')
        base=calc(m,official=True)
        rec=dict(feeds=len(base['ndcg']),rows=int(m.sum()),positives=int(yy.sum()),base=float(base['ndcg'].mean()))
        results={}
        def describe(ref,original):
            v=compare(ref,original,yy)
            v['ndcg']=float(ref['ndcg'].mean())
            v['oracle_choose_improving_feeds']=float(np.maximum(0,ref['ndcg']-original['ndcg']).mean())
            return v
        for a in ARMS:
            sham=a+'_sham'
            real=calc(m,fit[a]*dose[a]*raw[a][m],True)
            control=calc(m,fit[sham]*dose[sham]*raw[sham][m])
            fixed=calc(m,fit[a]*dose[a]*raw[sham][m])
            allweight=calc(m,fit[a]*raw[a][m])
            fullsham=calc(m,fit[a]*raw[sham][m])
            results[a]=dict(selected=describe(real,base),sham=describe(control,base),sham_fixed=describe(fixed,base),
                            real_vs_sham=describe(real,control),real_vs_sham_fixed=describe(real,fixed),
                            full_weight=describe(allweight,base),full_weight_sham_fixed=describe(fullsham,base))
        starts,size=components(ff);pos=yy>0
        def cover(mask):
            mask=mask[m]
            return dict(rows=int(mask.sum()),feeds=int(np.maximum.reduceat(mask,starts).sum()),
                        positives=int((pos&mask).sum()),deep_positive=int((pos&mask&(base['rank']>30)).sum()))
        rec['support']={k:cover(v) for k,v in dict(**support,unified=z[:,0]>0,either_incumbent=ob|rb,
              one_donor_two=z[:,9]>0,two_donors_two=z[:,10]>0,one_donor_two_only=(z[:,9]>0)&(z[:,10]==0),
              sham_one_donor_two=z[:,12]>0,sham_two_donors_two=z[:,13]>0,sham_literal=z[:,14]>0).items()}
        rec['agreement']={}
        for label,mask in [('all',common[m]),('positive',common[m]&pos)]:
            if np.any(mask):
                rec['agreement'][label]=dict(count=int(mask.sum()),real=float(z[m,3][mask].mean()),
                    sham=float(z[m,4][mask].mean()),uniform=float((1/z[m,1][mask]).mean()),
                    mean_margin=float(z[m,5][mask].mean()),sham_margin=float(z[m,6][mask].mean()))
        # Label oracle for independent per-row movement: keep unsupported order exactly.
        oracles={}
        for a,s in support.items():
            mm=s[m]
            v=np.where(mm, np.where(pos,1000.,-1000.),0.)
            oracles[a]=describe(calc(m,v),base)['delta']
        rec.update(primary_results=results,oracle_perfect_supported_scores=oracles)
        out[wave]=rec
    write('results',dict(waves=out))
    print('weights',fit,'dose',dose,flush=True)
    for k,w in out.items():
        print(k,w['support']['one'],{a:(round(v['selected']['delta'],8),round(v['full_weight']['delta'],8)) for a,v in w['primary_results'].items()},flush=True)

if __name__=='__main__':main()
