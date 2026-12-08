"""Project pair logits into the existing catalog slots and assess complete official feeds."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize
from scipy.special import expit
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,components,assess,compare,official_scorer
from ..agent.pilot import moved_slots
from ..agent.stage import NAMES,WORK as EXACT
from .stage import WORK
from .model import save,predict,stats

GRID=(0.,.25,.5,1.)

def project(group,a,b,margins):
    n=len(group);ix=np.arange(n);active=np.flatnonzero(group!=ix)
    # Pin one item in each connected component to remove the per-component constant.
    # Solving jointly for all arms gives the ordinary pointwise model its exact pairwise margins.
    lap=coo_matrix((np.tile([1.,1.,-1.,-1.],(len(a),1)).T.ravel(),
          (np.r_[a,b,a,b],np.r_[a,b,b,a])),shape=(n,n)).tocsr()
    rhs=np.column_stack([np.bincount(a,weights=v,minlength=n)-np.bincount(b,weights=v,minlength=n) for v in margins.T])
    u=np.zeros((n,rhs.shape[1]));u[active]=spsolve(lap[active][:,active].tocsc(),rhs[active])
    count=np.bincount(group,minlength=n)[group]
    for j in range(u.shape[1]):u[:,j]-=np.bincount(group,weights=u[:,j],minlength=n)[group]/count
    assert np.isfinite(u).all()
    return u

def slope(v,off,y,w):
    std=max(.01,np.sqrt(w@(v*v)));vn=v/std
    def obj(par):
        s=off+par[0]*vn
        return w@(np.logaddexp(0,s)-y*s)+.05*par[0]**2,[vn@(w*(expit(s)-y))+.1*par[0]]
    r=minimize(obj,[0.],jac=True,bounds=[(0.,None)],method='L-BFGS-B',options={'gtol':1e-11,'ftol':1e-15})
    assert r.success
    return float(r.x[0]/std)

def equal_feed_weight(feeds):
    ff,which,n=np.unique(feeds,return_inverse=True,return_counts=True)
    return 1./(len(ff)*n[which])

def main():
    d,bb,old,prior=make_baseline()
    f,i,y,t,cal=[d[k] for k in ['f','i','y','t','prior']]
    orig=np.load(EXACT/'groups.npz');group=orig['groups'][:,NAMES.index('cos95')]
    assert np.array_equal(f,orig['f']) and np.array_equal(i,orig['i'])
    val=np.load(WORK/'val.npz');meta=val['meta'];source=np.load(WORK/'source.npz');ids=np.unique(source['meta'][:,1:3])
    raw=meta[:,0,None].astype('i8')*120000000+meta[:,1:3];key=f.astype('i8')*120000000+i
    ia,ib=np.searchsorted(key,raw).T
    assert np.array_equal(key[ia],raw[:,0]) and np.array_equal(key[ib],raw[:,1]) and np.all(group[ia]==group[ib])
    assert np.array_equal(y[ia],meta[:,3]) and np.array_equal(y[ib],meta[:,4])
    w=np.load(WORK/'weights.npz');point,r,s,_=predict(val,w)
    corrections=project(group,ia,ib,np.column_stack((point,r,s)))
    g,rp,sp=corrections.T;reconstruction=g[ia]-g[ib]
    generic_error=float(np.max(np.abs(reconstruction-point)))
    assert generic_error<2e-5, generic_error
    different=y[ia]!=y[ib];e=different&old[ia]
    fw=equal_feed_weight(f[ia[e]]);ya=y[ia[e]];ar,br=ia[e],ib[e]
    offset=bb[ar].astype('f8')-bb[br]
    coef={'intrinsic':slope(g[ar]-g[br],offset,ya,fw)}
    gp=coef['intrinsic']*g
    coef['real']=slope(rp[ar]-rp[br],offset+gp[ar]-gp[br],ya,fw)
    coef['sham']=slope(sp[ar]-sp[br],offset+gp[ar]-gp[br],ya,fw)
    rs=coef['real']*rp;ss=coef['sham']*sp
    judge=official_scorer()
    def evaluate(m,adj,official=None):
        pred=moved_slots(group[m],bb[m],i[m],adj[m])
        return assess(pred,f[m],i[m],y[m],official)
    def pick(v,base):
        curve=[float(evaluate(cal,base+alpha*v)['ndcg'].mean()) for alpha in GRID]
        return GRID[int(np.argmax(curve))],curve
    zero=np.zeros(len(bb),'f8')
    alpha={};grid={}
    alpha['intrinsic'],grid['intrinsic']=pick(gp,zero)
    base=alpha['intrinsic']*gp
    for k,p in [('real',rs),('sham',ss)]:alpha[k],grid[k]=pick(p,base)
    early_edges=old[ia]
    real_amp=float(np.sqrt(np.mean((rp[ia[early_edges]]-rp[ib[early_edges]])**2)))
    sham_amp=float(np.sqrt(np.mean((sp[ia[early_edges]]-sp[ib[early_edges]])**2)))
    rms_factor=real_amp/max(sham_amp,1e-12)
    # No outer label enters any coefficient, scale or gate.
    save('frozen',dict(ridge_slopes=coef,alpha=alpha,calibration_grid=grid,fit_informative_feeds=len(np.unique(f[ar])),
        fit_edges=len(ya),graph_edges=len(ia),rms_matching_factor_for_sham=rms_factor,pointwise_pair_recovery_max_abs=generic_error,prior_sha=prior['prior_sha256']))
    fresh=~np.isin(meta[:,1:3],ids).any(1)
    stems={'base':zero,'intrinsic':base,'real':base+alpha['real']*rs,'sham':base+alpha['sham']*ss,
           'sham_fixed':base+alpha['real']*ss,
           'sham_same_total_weight':base+alpha['real']*coef['real']*sp,
           'sham_same_rms':base+alpha['real']*coef['real']*rms_factor*sp,'intrinsic_full':gp,'real_full':gp+rs,'sham_full':gp+ss}
    report={}
    for wave,m in [('fit',old),('prior',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        yy=y[m]
        actual_scores={k:moved_slots(group[m],bb[m],i[m],z[m]) for k,z in stems.items()}
        ref={k:assess(v,f[m],i[m],yy,judge) for k,v in actual_scores.items()}
        locations=np.flatnonzero(m)
        assert np.array_equal(ref['base']['rank'],assess(bb[m],f[m],i[m],yy)['rank'])
        relevant=[(k,'base') for k in stems if k!='base']+[('real',k) for k in ('intrinsic','sham','sham_fixed','sham_same_total_weight','sham_same_rms')]+[('real_full',k) for k in ('intrinsic_full','sham_full')]
        comp={u+'_vs_'+v:compare(ref[u],ref[v],yy) for u,v in relevant}
        decision={}
        for tag,mask in [('all',different&m[ia]),('both_new',different&m[ia]&fresh),('two_histories',different&m[ia]&(val['check'][:,0]>=2))]:
            a,b=ia[mask],ib[mask];em=meta[mask]
            omega=equal_feed_weight(em[:,0]);corr=stats(em[:,3],{'intrinsic':point[mask],'real':(point+r)[mask],'sham':(point+s)[mask],
                'native_residual':r[mask],'sham_residual':s[mask]},omega)
            loc_a=np.searchsorted(locations,a);loc_b=np.searchsorted(locations,b)
            cur={k:(v[loc_a].astype('f8')-v[loc_b]) for k,v in actual_scores.items()}
            paired=stats(em[:,3],cur,omega)
            decision[tag]=dict(feeds=len(np.unique(em[:,0])),edges=len(em),source_only=corr,with_recipient=paired)
        report[wave]=dict(feeds=len(ref['base']['ndcg']),base=float(ref['base']['ndcg'].mean()),
            ndcg={k:float(v['ndcg'].mean()) for k,v in ref.items()},comparisons=comp,actual_close_choices=decision)
        print(wave,alpha,{k:round(v['delta'],8) for k,v in comp.items() if k in ('real_vs_base','real_full_vs_base','real_full_vs_intrinsic_full','real_full_vs_sham_full')},
             decision['both_new']['edges'],{k:round(v['accuracy'],5) for k,v in decision['both_new']['source_only'].items()},flush=True)
    save('official',dict(waves=report))
if __name__=='__main__':main()
