"""Predict boundaries of historical recommendation slates from published past actions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ....sequential_transducer.data import vectors

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-observed-history-boundaries')
CODE_DIM=10
ARMS=('true','codes','sham')


def units(bank,idx):
    v=bank[np.maximum(idx,0)].astype('f4')
    v/=np.maximum(1,np.linalg.norm(v,axis=-1,keepdims=True))
    v[idx<0]=0
    return v


def features(left,right,history):
    lv,lc,lt,ls=left
    rv,rc,rt,rs=right
    hv,hcat=history
    sim=np.einsum('ij,ij->i',lv,rv)
    lh=np.einsum('ij,ikj->ik',lv,hv);rh=np.einsum('ij,ikj->ik',rv,hv)
    valid=np.any(hv!=0,axis=2)
    n=np.maximum(1,valid.sum(1))
    def maximum(v):
        return np.where(valid.any(1),np.where(valid,v,-2).max(1),0)
    cols=[lc==rc,lt==rt,ls==rs,ls==0,rs==0,ls==1,rs==1,lt==1,rt==1,(ls==1)&(rs==1)&(lt==1)&(rt==1),
          sim,np.maximum(0,sim-.5),np.maximum(0,sim-.8),~np.any(lv,axis=1),~np.any(rv,axis=1),
          (lh*valid).sum(1)/n,(rh*valid).sum(1)/n,maximum(lh),maximum(rh),maximum(lh)-maximum(rh),
          ((hcat==lc[:,None])&valid).sum(1)/n,((hcat==rc[:,None])&valid).sum(1)/n]
    return np.column_stack(cols).astype('f4')


def records(table,rows,bank):
    def side(prefix):
        return (units(bank,table[prefix+'_idx'][rows]),*[table[prefix+'_'+k][rows] for k in ('cat','type','source')])
    idx=table['history_idx'][rows,:8]
    return features(side('left'),side('right'),(units(bank,idx),table['history_cat'][rows,:8]))

def code_key(lt,ls,rt,rs):
    return (((lt.astype('i4')*32+ls)*16+rt)*32+rs)


def train(exact=False):
    between=dict(np.load(WORK/'between.npz'));within=dict(np.load(WORK/'within.npz'))
    pairs=dict(np.load(WORK/'matches.npz'))
    br=pairs['between_row']
    wr=pairs['within_other_uid'] if exact else pairs['within_row']
    assert br.min()>=0
    good=(wr>=0)&between['exclusive'][br]
    if exact:
        good &= pairs['other_uid_both_categories']&pairs['other_uid_both_codes']
    br,wr=br[good],wr[good]
    side=between['split'][br]
    assert np.array_equal(side,within['split'][wr])
    fit=side==1;hold=side==2
    assert fit.any() and hold.any()
    tr=np.r_[between['uid'][br[fit]],within['uid'][wr[fit]]]
    ho=np.r_[between['uid'][br[hold]],within['uid'][wr[hold]]]
    assert not len(np.intersect1d(tr,ho))
    bank=vectors('train')
    x=np.stack((records(between,br,bank),records(within,wr,bank)),axis=1)
    mu=x[fit].mean((0,1));sd=np.maximum(x[fit].std((0,1)),.04)
    x=(x-mu)/sd
    flip=np.random.default_rng(57021).integers(0,2,size=fit.sum())
    result={'fit_pairs':int(fit.sum()),'held_pairs':int(hold.sum()),'held_buyers':len(np.unique(between['uid'][br[hold]]))}
    models=[]
    for arm in ARMS:
        full=x.shape[-1]
        width=CODE_DIM if arm=='codes' else full
        v=x[fit,0,:width]-x[fit,1,:width]
        if arm=='sham': v=v*(1-2*flip)[:,None]
        def objective(w):
            m=v@w
            return np.logaddexp(0,-m).mean()+.05*(w@w), -v.T@expit(-m)/len(m)+.1*w
        opt=minimize(objective,np.zeros(width),jac=True,method='L-BFGS-B')
        assert opt.success
        w=np.zeros(full);w[:width]=opt.x
        models.append(w)
        m=(x[hold,0]-x[hold,1])@w
        # Some buyers can contribute multiple real boundaries. Give each buyer equal total weight.
        us=between['uid'][br[hold]]
        _,inv,cnt=np.unique(us,return_inverse=True,return_counts=True)
        votes=(m>0)+.5*(m==0)
        result[arm]={'accuracy':float(votes.mean()),'buyer_accuracy':float(np.sum(votes/cnt[inv])/len(cnt)),
                     'ties':int((m==0).sum())}
    ww=np.stack(models,axis=-1)
    def codes(t,row):
        return code_key(*[t[s+'_'+k][row] for s in ('left','right') for k in ('type','source')])
    cc,nn=np.unique(np.r_[codes(between,br[fit]),codes(within,wr[fit])],return_counts=True)
    np.savez(WORK/('exact-model.npz' if exact else 'model.npz'),mu=mu,sd=sd,weights=ww,supported_codes=cc[nn>=5])
    file=HERE/('exact-source.json' if exact else 'source-model.json')
    file.write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--exact',action='store_true')
    train(args.parse_args().exact)
