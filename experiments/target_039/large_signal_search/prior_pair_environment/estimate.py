import json
import numpy as np
import polars as pl
from scipy.stats import rankdata
from .stage import WORK, SOURCE, HERE
from ..reversed_exposures.preferences import matrix

def previous_scores(h,obs,cut,rng):
    frac=lambda x: x[...,7]/np.maximum(1,x[...,6]-2)
    mu=h[:,3].mean()
    # Permute strictly historical orders, keeping margins by time wherever possible.
    sham=h[:,3].copy()
    for g in np.unique((cut-h[:,2])//(2*86400)):
        ids=np.flatnonzero((cut-h[:,2])//(2*86400)==g)
        sham[ids]=sham[rng.permutation(ids)]
    scores=[]
    age=np.exp(-(cut-h[:,2])/(2*86400))
    for row in obs:
        dist=(np.abs(np.log(h[:,6]/row[6]))+3*np.abs(frac(h)-frac(row))+.65*(h[:,8]!=row[8])
             +np.abs(h[:,9]/h[:,6]-row[9]/row[6])
             +.5*np.abs(np.log((h[:,4]+3)/(row[4]+3)))+.5*np.abs(np.log((h[:,5]+3)/(row[5]+3)))
             +.15*(h[:,4]%2!=row[4]%2)+.15*(h[:,5]%2!=row[5]%2))
        hash_overlap=((h[:,10:]==row[10:])&(row[10:]>=0)).sum(1)
        w=age*np.exp(-2*dist)*(1+2*hash_overlap)
        scores.append([(w@order+2*mu)/(w.sum()+2) for order in (h[:,3],sham)])
    return scores,mu

def prior():
    edges=pl.read_parquet(WORK/'edge.parquet')
    panel=pl.read_parquet(SOURCE/'panel.parquet').sort('held','key','flip')
    pair=panel.filter(pl.col('flip')==0)
    assert edges['key'].n_unique()==len(pair) and pair['key'].n_unique()==len(pair)
    which=np.searchsorted(edges['key'].to_numpy(),pair['key'].to_numpy())
    np.testing.assert_array_equal(edges['key'].to_numpy()[which],pair['key'])
    feeds=panel['feed_id'].to_numpy().reshape(-1,2)
    time=panel['timestamp'].to_numpy().reshape(-1,2)
    cut=time.min(1)
    a=np.fromfile(WORK/'events.bin',dtype='i4').reshape(-1,13)
    a=a[np.lexsort((a[:,1],a[:,2],a[:,0]))]
    start=np.r_[0,np.cumsum(np.bincount(a[:,0],minlength=len(pair)))]
    cols=['n','a_first','older_days','cat0','cat1','other_same','parity_top','parity_bottom','external_minhash','z','sham','mu']
    features=np.zeros((len(pair),len(cols)),dtype=float)
    rng=np.random.default_rng(20261120)
    for k,e in enumerate(which):
        rows=a[start[e]:start[e+1]]
        t=rows[:,2]
        h=rows[:np.searchsorted(t,cut[k])]
        ix=[np.flatnonzero(rows[:,1]==v).item() for v in feeds[k]]
        obs=rows[ix]
        assert (obs[:,3]==[1,0]).all() and (obs[:,2]==time[k]).all()
        features[k,:2]=len(h),h[:,3].sum()
        if len(h)<4 or h[:,3].max()==h[:,3].min():continue
        assert h[:,2].max()<cut[k] and not np.isin(feeds[k],h[:,1]).any()
        frac=lambda x: x[...,7]/np.maximum(1,x[...,6]-2)
        features[k,2:9]=[(cut[k]-h[:,2].max())/86400,frac(obs[0]),frac(obs[1]),obs[0,8]==obs[1,8],
                    obs[0,4]%2==obs[1,4]%2,obs[0,5]%2==obs[1,5]%2,
                    np.sum((obs[0,10:]==obs[1,10:])&(obs[0,10:]>=0))]
        scores,mu=previous_scores(h,obs,cut[k],rng)
        features[k,9:11]=np.subtract(*scores)
        features[k,11]=mu
    np.savez(WORK/'prior.npz',v=features,cols=np.array(cols),keys=pair['key'].to_numpy())
    print('Prior inventory',len(a),len(pair),int(((features[:,0]>=4)&(features[:,1]>0)&(features[:,1]<features[:,0])).sum()),flush=True)

def auc(y,score):
    y=np.asarray(y)>0
    if min(y.sum(),(~y).sum())==0:return None
    return float((rankdata(score)[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum()))

def estimate():
    panel=pl.read_parquet(SOURCE/'panel.parquet').sort('held','key','flip')
    p=panel.filter(pl.col('flip')==0)
    row=lambda col: panel[col].to_numpy().reshape(-1,2)
    held=p['held'].to_numpy()
    src=pl.read_parquet(SOURCE/'features.parquet').sort('held','key','flip','role')
    assert src.select('held','key','flip','feed_id').unique(maintain_order=True).equals(panel.select('held','key','flip','feed_id'))
    bank=np.load(WORK/'prior.npz')
    np.testing.assert_array_equal(bank['keys'],p['key'])
    v={k:a for k,a in zip(bank['cols'],bank['v'].T)}
    gate=(v['n']>=4)&(v['a_first']>0)&(v['a_first']<v['n'])
    train=(~held)&gate;test=held&gate
    time=row('timestamp')
    assert np.all(time[:,0]!=time[:,1])
    chron=np.where(time[:,0]>time[:,1],1.,-1.)
    # D and Y each compare the same canonical listing across the two buyers (late minus early).
    D=chron; winner=row('a_won').astype(float)
    Y=(winner[:,0]-winner[:,1])*chron
    gap=np.log((row('bottom_pos')+3)/(row('top_pos')+3))
    ixmin=row('top_pos')
    ixmax=row('bottom_pos')
    counts=row('size').astype(float)
    hist=np.column_stack([v['z']*chron,v['sham']*chron])
    X=matrix(src).reshape(len(p),2,2,-1)
    ab=X[:,:,0]-X[:,:,1]
    X=(ab[:,0]-ab[:,1])*chron[:,None]
    rawX=X.copy()
    # Descriptors of unordered slots and menu rather than the candidate occupying either slot.
    symm=np.column_stack([gap.mean(1),np.log(counts).mean(1),(np.log(counts[:,0])-np.log(counts[:,1]))*chron,
           (np.log(ixmin[:,0]+3)-np.log(ixmin[:,1]+3))*chron,(np.log(ixmax[:,0]+3)-np.log(ixmax[:,1]+3))*chron,
           (v['cat0']-v['cat1'])*chron,v['other_same'],v['parity_top'],v['parity_bottom'],
           v['external_minhash'],np.log1p(v['n']),v['mu'],np.abs(time[:,0].astype(float)-time[:,1])/86400])
    n0=symm.shape[1]+1
    xx=np.column_stack([symm,X])
    mu=xx[train].mean(0);sd=xx[train].std(0).clip(.001)
    xx=np.column_stack([np.ones(len(xx)),(xx-mu)/sd])
    # Unpenalized projection for the first stage and the IV moment.
    lin=lambda lhs,rhs:np.linalg.lstsq(lhs,rhs,rcond=1e-9)[0]
    resid=lambda rhs: rhs-xx@(lin(xx[train],rhs[train]))
    yres,dres,zres=resid(Y),resid(D),resid(hist)
    dr=lin(xx[train],D[train])
    thresholds={'all':gate,'same_slot_parities':gate&(v['parity_top']>0)&(v['parity_bottom']>0),
                'both_reached':gate&(row('reached')>=ixmax).all(1),
                'external_positive_both':gate&(row('reached')>ixmax).all(1),
                'same_category_menu':gate&(v['other_same']>0)&(np.abs(v['cat0']-v['cat1'])<=.15),
                'other':gate&~(row('reached')>=ixmax).all(1)}
    report={'panel_rows':[int((~held).sum()),int(held.sum())],
            'qualified_pairs':{},'first_stage':{},'source':{}}
    buyers=row('user_id')
    assert not np.intersect1d(buyers[train],buyers[test]).size
    for key,g in thresholds.items():
        report['qualified_pairs'][key]=[int((g&~held).sum()),int((g&held).sum())]
    beta={};first={'ordinary':xx@dr}
    theta_ols=(dres[train]@yres[train])/(dres[train]@dres[train])
    theta={'ordinary':theta_ols}
    for j,name in enumerate(('historical','shuffled')):
        zr=zres[:,j];zt=zr[train];dt=dres[train]
        first_coef=(zt@dt)/(zt@zt)
        first[name]=xx@dr+first_coef*zr
        theta[name]=(zt@yres[train])/(zt@dt)
        # Two-buyer dyadic cluster correction: aggregate edge scores on both nodes and subtract their duplicate contribution.
        # Repeated pairs of identical BUYERS occur when they shared multiple candidate comparisons.
        moment=zt*(dt-first_coef*zt)
        u=buyers[train]
        _,idx=np.unique(u,return_inverse=True);idx=idx.reshape(u.shape)
        by_user=np.bincount(idx.ravel(),weights=np.repeat(moment,2))
        pair_user=np.sort(u,axis=1).astype('u8');user_key=(pair_user[:,0]<<32)|pair_user[:,1]
        ig=np.unique(user_key,return_inverse=True)[1]
        by_pair_users=np.bincount(ig,weights=moment)
        se=np.sqrt(max(0,by_user@by_user-by_pair_users@by_pair_users))/(zt@zt)
        report['first_stage'][name]={'first_stage_coef':float(first_coef),'dyadic_cluster_se':float(se),'dyadic_t_squared':float((first_coef/se)**2),
             'IV_theta':float(theta[name]),'source_buyer_clusters':int(len(by_user)),
             'correlation_z_with_preexisting_buyer_deltas':{str(k):(float(np.corrcoef(hist[train,j],rawX[train,k])[0,1]) if rawX[train,k].std()>1e-12 else None) for k in range(8)},
             'source_hold':{}}
        for tag,g in thresholds.items():
            idx=test&g
            if idx.sum()==0:continue
            pred=first[name][idx];ref=first['ordinary'][idx]
            report['first_stage'][name]['source_hold'][tag]=dict(n=int(idx.sum()),auc=auc(D[idx],pred),auc_without_prior=auc(D[idx],ref),
                   mse_gain=float(np.mean((D[idx]-ref)**2-(D[idx]-pred)**2)),accuracy=float(((pred>0)==(D[idx]>0)).mean()),
                   naked_prior_auc=auc(D[idx],hist[idx,j]),raw_z_association=float(np.corrcoef(hist[idx,j],D[idx])[0,1]))
    # Fit a regularized predictive slope for transfer, given each arm's estimated slot effect.
    mat=xx[train].T@xx[train]; penalty=np.full(mat.shape[0],.025*train.sum());penalty[:n0]=.00001*train.sum();penalty[0]=0
    for name,t in theta.items():
        w=np.linalg.solve(mat+np.diag(penalty),xx[train].T@(Y[train]-t*D[train]))
        beta[name]=w[n0:]/sd[n0-1:]
        pred=xx@w+t*D
        report['source'][name]={'slot_effect':float(t)}
        for tag,g in thresholds.items():
            ix=test&g
            if not ix.any():continue
            ii=ix&(Y!=0)
            report['source'][name][tag]={'pairs':int(ix.sum()),'discordant_outcomes':int(ii.sum()),
                    'change_mse':float(np.mean((pred[ix]-Y[ix])**2)),'discordant_auc':auc(Y[ii],pred[ii]),
                    'discordant_accuracy':float(np.mean((pred[ii]>0)==(Y[ii]>0))) if ii.any() else None}
    np.savez(WORK/'beta.npz',**beta)
    print('Qualified',report['qualified_pairs'],'source',[(k,r['dyadic_t_squared'],r['source_hold']['all']) for k,r in report['first_stage'].items()],flush=True)
    (HERE/'source.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    prior()
    estimate()
