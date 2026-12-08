"""Frozen validation of event geometry and erased identities on the full official metric."""
import numpy as np
from ...catalog_comparisons.agent.stage import WORK as CAND
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer
from ...supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from .raw import WORK,save

GRID=(0.,.25,.5,1.)


def log_probability(f,y,z):
    at,n=components(f)
    d=z.astype('f8')-np.repeat(np.maximum.reduceat(z,at),n)
    return float((np.add.reduceat(y*d,at)/np.add.reduceat(y,at)-np.log(np.add.reduceat(np.exp(d),at))).mean())


def pairs(f,cat,y,b,rank,support):
    ans=[]
    for a,n in zip(*components(f)):
        eligible=np.flatnonzero(support[a:a+n])+a
        pos=eligible[y[eligible]==1];neg=eligible[y[eligible]==0]
        if not len(pos) or not len(neg):continue
        p,k=np.where((cat[pos,None]==cat[None,neg])&(abs(rank[pos,None]-rank[None,neg])<=3))
        if len(k):
            best=np.argmin(abs(b[pos[p]]-b[neg[k]]))
            ans.append((pos[p[best]],neg[k[best]]))
    return np.asarray(ans,'i4').reshape(-1,2).T


def main():
    d,b,old,_=make_baseline();f,i,y,t,cal=(d[k] for k in ('f','i','y','t','prior'))
    can=np.load(CAND/'groups.npz')
    np.testing.assert_array_equal(can['i'],i);np.testing.assert_array_equal(can['f'],f)
    cat=can['cat'];s=np.load(WORK/'scores.npy',mmap_mode='r')
    masks={'cal':cal,'early':(t>FIT_END)&(t<=TUNE_END),'late':t>TUNE_END}
    assert [len(np.unique(f[m])) for m in [old,*masks.values()]]==[5006,2524,2069,4811]
    judge=official_scorer()
    def add(base,p,alpha):
        return (base.astype('f8')+float(alpha)*p).astype('f4') if alpha else base
    def fit(base,x):
        beta=target_fit(x[old].astype('f8'),base[old].astype('f8'),y[old],f[old])
        delta=x@beta
        grid=[float(assess(add(base[cal],delta[cal],a),f[cal],i[cal],y[cal])['ndcg'].mean()) for a in GRID]
        alpha=GRID[np.argmax(grid)]
        return beta,alpha,dict(coefficients=beta.tolist(),alpha=alpha,grid=list(GRID),cal_ndcg=grid),add(base,delta,alpha)
    envelope,env_alpha,env_note,geom=fit(b,s[:,:2])
    results={};frozen={'shape':env_note};inputs={}
    for arm,base,real,sham in [('amplitude',geom,s[:,2:7],s[:,7:12]),('hidden_return',b,s[:,12:15],s[:,15:18])]:
        fits={}
        for lab,x in [('real',real),('placebo',sham)]:
            beta,alpha,info,z=fit(base,x)
            fits[lab]=(beta,alpha,z);frozen[arm+'_'+lab]=info
        beta,alpha,z=fits['real'];placebo_beta,placebo_alpha,placebo_z=fits['placebo']
        inputs[arm]=(base,real,sham,beta,{'base':b,'reference':base,'real':z,'placebo':placebo_z,
          'placebo_real_weights':add(base,sham@beta,alpha),'placebo_fixed_dose':add(base,sham@placebo_beta,alpha),
          'real_full_dose':add(base,real@beta,1),'placebo_full_dose':add(base,sham@placebo_beta,1)})
    save('frozen',frozen)
    for arm,(base,real,sham,beta,cases) in inputs.items():
        support=np.max(abs(real-sham),axis=1)>1e-7
        active=np.any(real!=0,axis=1)|np.any(sham!=0,axis=1)
        norm_mixed=(np.max(abs(s[:,5:7]),axis=1)>1e-7)|(np.max(abs(s[:,10:12]),axis=1)>1e-7)
        results[arm]={}
        for wave,m in masks.items():
            fm,im,ym,cm,bm=f[m],i[m],y[m],cat[m],base[m]
            ref=assess(b[m],fm,im,ym,judge);anchor=assess(bm,fm,im,ym)
            pp,nn=pairs(fm,cm,ym,b[m],ref['rank'],support[m])
            def rate(v):
                return dict(n=len(pp),correct=int((v[pp]>v[nn]).sum()),ties=int((v[pp]==v[nn]).sum()),
                            accuracy=float(np.mean((v[pp]>v[nn])+.5*(v[pp]==v[nn]))) if len(pp) else None)
            st,n=components(fm);rows=active[m]
            wave_results={'feeds':len(st),'candidates':len(ym),'eligible_pair':rate(bm),
               'support':dict(rows_with_any_response=int(rows.sum()),feeds_with_any_response=int(np.maximum.reduceat(rows,st).sum()),
                    positives=int(ym[rows].sum()),rows_real_sham_differ=int(support[m].sum()),positive_on_real_sham_difference=int(ym[support[m]].sum())),
               'marginal_pair_real':rate(real[m]@beta),'marginal_pair_placebo':rate(sham[m]@beta),'arms':{}}
            if arm=='amplitude':
                mp,mn=pairs(fm,cm,ym,b[m],ref['rank'],(norm_mixed&support)[m])
                def mix(v):return [int((v[mp]>v[mn]).sum()),int((v[mp]==v[mn]).sum()),len(mp)]
                wave_results['mixed_pairs']={k:mix(v[m]) for k,v in cases.items()}
            for lab,z in cases.items():
                v=z[m];out=assess(v,fm,im,ym,judge)
                wave_results['arms'][lab]=dict(ndcg=float(out['ndcg'].mean()),log_probability=log_probability(fm,ym,v),
                    versus_public=compare(out,ref,ym),versus_reference=compare(out,anchor,ym),pair=rate(v))
            if arm=='hidden_return':
                v=b[m].astype('f8')
                v[rows]+=np.where(ym[rows],100.,-100.)
                best=assess(v,fm,im,ym)
                wave_results['support']['oracle_all_supported_rows_delta_vs_public']=float((best['ndcg']-ref['ndcg']).mean())
            results[arm][wave]=wave_results
    save('results',results)
    for arm,waves in results.items():
        for wave,d in waves.items():
            print(arm,wave,[(k,round(v['versus_public']['delta'],8),round(v['log_probability'],6)) for k,v in d['arms'].items()])
if __name__=='__main__':main()
