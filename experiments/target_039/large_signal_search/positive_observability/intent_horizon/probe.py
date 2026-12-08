"""Fit early same-menu contrasts and evaluate frozen, oriented mappings on complete slates."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .data import ARCHIVE,WORK,save
from ..data.stage import WORK as OBS
from ...input_information.sequence_negatives.assess import hash64
from ...metric_calibrated_training.policy.method import segment_indices
from ...target_guided_updates.evaluate import assess,compare,official_scorer

ARMS=('real','sham','long')
GRID=(0.,1/32,1/16,1/8,1/4)


def choose(d, mask):
    ids=np.flatnonzero(mask)
    if not len(ids):return ids
    h=hash64((d['feed'][ids].astype('u8')<<32)+d['item'][ids,1].astype('u8'))
    dist=abs(d['pos'][ids,0]-d['pos'][ids,1])
    ix=ids[np.lexsort((h,dist,~d['event'][ids],d['uid'][ids]))]
    return ix[np.r_[True, d['uid'][ix][1:]!=d['uid'][ix][:-1]]]


def outcomes(margin):
    if len(margin)==0:return dict(n=0)
    return dict(n=len(margin),wins=int((margin>0).sum()),ties=int((margin==0).sum()),
                accuracy=float(((margin>0)+.5*(margin==0)).mean()),loss=float(np.logaddexp(0.,-margin).mean()))


def fit():
    d=dict(np.load(WORK/'source.npz'))
    fit = d['split']==1
    delta_pos=d['pos'][:,0]-d['pos'][:,1]
    nuisance=np.column_stack((d['nuis'],np.sign(delta_pos),np.clip(delta_pos/10,-3,3)))
    train=choose(d,fit&d['valid'])
    choices={}; margins={}
    for arm in ('no_history',*ARMS):
        x=nuisance if arm=='no_history' else np.column_stack((nuisance,d[arm]))
        scale=np.maximum(np.sqrt(np.mean(np.square(x[train],dtype='f8'),axis=0)),1e-5)
        a=np.clip(x/scale,-5,5)
        # The positive side is written first, every feature is antisymmetric and no intercept is fitted.
        def objective(w):
            z=a[train]@w;penalty=.06
            return np.logaddexp(0.,-z).mean()+.5*penalty*(w@w), -(a[train].T@expit(-z))/len(z)+penalty*w
        sol=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'gtol':1e-9})
        assert sol.success
        margins[arm]=a@sol.x
        if arm!='no_history':
            m=nuisance.shape[1]
            margins[arm+'_only']=a[:,m:]@sol.x[m:]
            choices[arm]=(scale[m:],sol.x[m:])
    margins['recent_wins']=d['real'][:,0]
    eq=d['event'];near=abs(delta_pos)<=10
    first_index=np.empty(len(fit),'i4')
    for sh in np.unique(d['part']):
        ids=np.flatnonzero(d['part']==sh)
        ctx=np.load(OBS/'anchor16'/f'{sh:03d}'/'context.npy',mmap_mode='r')
        # save and compare first item relative to the oldest event of the added portion
        first_index[ids]=ctx[d['local'][ids],4]
    occ=np.load(OBS/'recovered-zeros'/'occurrences.npy',mmap_mode='r')
    rr=occ[np.isin(occ[:,4],np.unique(d['feed']))];fids,ii=np.unique(rr[:,4],return_inverse=True)
    max_slot=np.full(len(fids),-1,'i4');np.maximum.at(max_slot,ii,rr[:,12])
    first_index-=1+max_slot[np.searchsorted(fids,d['feed'])]
    assert np.all(first_index>=0)
    masks={'all':np.ones(len(d['uid']),bool),'with_windows':d['valid'],'near':near&d['valid'],
           'near_same_codes':near&eq&d['valid'],'all_conflicts':d['switch'],
           'near_conflicts':near&d['switch'],'primary':near&eq&d['switch'],
           'primary_strict':near&eq&d['switch']&d['strict'],'primary_24h':near&eq&d['switch']&(d['gap']<=86400),
           'primary_first5_observed':near&eq&d['switch']&(first_index<5),
           'wide_first5_observed':d['valid']&(first_index<5),
           'near_codes_higher':near&eq&d['valid']&(delta_pos<0),'near_codes_lower':near&eq&d['valid']&(delta_pos>0),
           'primary_recent_for_A':near&eq&d['switch']&(d['real'][:,0]>0),
           'primary_recent_for_B':near&eq&d['switch']&(d['real'][:,0]<0)}
    out={'training_pairs_one_per_buyer':len(train),'cohorts':{}}
    for tag,sel in masks.items():
        tab={}
        for period,code in [('fit',1),('hold',2)]:
            valid=sel&(d['split']==code)
            ix=choose(d,valid)
            tab[period]={'pairs':int(valid.sum()),'menus':len(np.unique(d['feed'][valid])),'users':len(ix)}
            if period=='hold':tab[period]['scores']={name:outcomes(values[ix]) for name,values in margins.items()}
        out['cohorts'][tag]=tab
    pack={k+'_'+suffix:v[j] for k,v in choices.items() for j,suffix in enumerate(('scale','coef'))}
    np.savez(WORK/'model.npz',**pack);save('source',out)
    print('source',[(k,v['fit']['users'],v['hold']['users']) for k,v in out['cohorts'].items()],flush=True)


def evaluate():
    v=dict(np.load(ARCHIVE));z=dict(np.load(WORK/'val.npz'));model=dict(np.load(WORK/'model.npz'))
    f,i,b,y,off=(v[k] for k in ('f','i','b','y','off'))
    pools={p:segment_indices(off,np.flatnonzero(v[p])) for p in ('fit','cal','early','late')}
    idx,o=pools['fit'];size=np.diff(o);w=1./(len(size)*np.repeat(size,size))
    center=b[idx]-np.repeat(np.add.reduceat(b[idx].astype('f8'),o[:-1])/size,size)
    brms=np.sqrt(w@center**2)
    oracle=official_scorer()
    out={'baseline_rms':float(brms),'dose_grid':GRID,'variants':{}}
    def evaluate_scores(s,t,judge=False):
        rr=pools[t][0]
        return assess(s[rr],f[rr],i[rr],y[rr],oracle if judge else None)
    ref={p:evaluate_scores(b,p,p in ('early','late')) for p in ('cal','early','late')}
    raw={k:np.clip(z[k]/model[k+'_scale'],-5,5)@model[k+'_coef'] for k in ARMS}
    for scope,sel in [('switch',z['switch']),('wide',z['valid'])]:
        a,c=z['a'][sel],z['b'][sel];g=z['g'][sel]
        assert np.all(b[a]>=b[c])
        corr={};wave={};cov={};upper={}
        for k in ARMS:
            corr[k]=np.zeros(len(f),'f8')
            corr[k][a]=.5*raw[k][sel];corr[k][c]=-.5*raw[k][sel]
        common=brms/np.sqrt(w@corr['real'][idx]**2)
        cal=pools['cal'][0]
        def outcome(k,t,alpha,verify=False):
            rr=pools[t][0]
            s=(b[rr].astype('f8')+common*alpha*corr[k][rr]).astype('f4')
            return assess(s,f[rr],i[rr],y[rr],oracle if verify else None)
        deltas=[float((outcome('real','cal',u)['ndcg']-ref['cal']['ndcg']).mean()) for u in GRID]
        selected=GRID[int(np.argmax(deltas))]
        flip=(y[a]<y[c])&(b[a]>b[c])
        ideal=b.copy();ideal[a[flip]]=b[c[flip]];ideal[c[flip]]=b[a[flip]]
        for p in ('cal','early','late'):
            rr,_=pools[p];mask=v[p][g];pairrows=np.r_[a[mask],c[mask]]
            cov[p]=dict(pairs=int(mask.sum()),feeds=len(np.unique(g[mask])),
                        candidates=len(pairrows),positives=int(y[pairrows].sum()),all_positives=int(y[rr].sum()),
                        pair_labels_differ=int((y[a[mask]]!=y[c[mask]]).sum()),swappable_positives=int((flip&mask).sum()))
            if p=='cal':continue
            upper[p]=compare(evaluate_scores(ideal,p),ref[p],y[rr])
            wave[p]={'base_ndcg':float(ref[p]['ndcg'].mean())}
            for name,alpha in [('selected',selected),('fixed_eighth',.125)]:
                result={k:outcome(k,p,alpha,k=='real' and name=='selected') for k in ARMS}
                wave[p][name]={k:dict(ndcg=float(sc['ndcg'].mean()),**compare(sc,ref[p],y[rr])) for k,sc in result.items()}
                wave[p][name]['real_vs_sham']=compare(result['real'],result['sham'],y[rr])
                wave[p][name]['real_vs_long']=compare(result['real'],result['long'],y[rr])
        out['variants'][scope]=dict(cal_deltas=deltas,selected=selected,scale=float(common),coverage=cov,
                                    swappable_oracle=upper,waves=wave)
        print(scope,selected,[(p,wave[p]['selected']['real']['delta'],wave[p]['fixed_eighth']['real']['delta']) for p in ('early','late')],flush=True)
    save('ranking',out)

if __name__=='__main__':
    import sys
    {'fit':fit,'evaluate':evaluate}[sys.argv[1]]()
