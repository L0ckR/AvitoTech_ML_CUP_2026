"""Forward source-held test of candidate-specific directional information after existing profile scores."""
import json
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from .model import StateForecaster
from .run import ARMS,HERE,WORK,RAW_TRAIN,clocks,common_predict,full_predictions,tangent,table_and_remap,unit


def held_pack(device,selected=None,ranking=False):
    fields=['feed','uid','ts','next_ts','user','next_user','hist_idx','hcat','htype','hsource','hist_mask']
    with np.load(WORK/'train.npz') as pack:
        valid=pack['held'].astype(bool)&pack['state_valid'].astype(bool)
        idx=np.flatnonzero(valid) if selected is None else np.asarray(selected)
        assert np.all(valid[idx])
        d={k:pack[k][idx] for k in fields};old=pack['offset'];n=np.diff(old)[idx];off=np.r_[0,np.cumsum(n)]
        ix=np.repeat(old[idx]-off[:-1],n)+np.arange(off[-1])
        d.update(size=n,offset=off)
        fields=['cat','raw','cand_idx']
        if ranking:fields+=['item','target','cand_has_vec']
        for k in fields:d[k]=pack[k][ix]
        for k in ['pair_pos','pair_hard','pair_neg']:
            v=pack[k][idx];d[k]=np.where(v>=0,v-old[idx]+off[:-1],-1)
    vec,(d['hist_idx'],d['cand_idx'])=table_and_remap(RAW_TRAIN,d['hist_idx'],d['cand_idx'])
    bank={k:torch.from_numpy(np.ascontiguousarray(d[k])).to(device) for k in ['hist_idx','cand_idx','cat','raw','offset','hcat','htype','hsource','hist_mask']}
    u=unit(d['user'].astype('f4'));clk=clocks(d['ts'])
    bank.update(table=vec.to(device),u=torch.as_tensor(u,device=device),clk=torch.as_tensor(clk,device=device))
    return d,bank,u,clk


def logit_fit(x):
    # Positive listing is always the labelled member. No intercept allows swapping the pair without changing its likelihood.
    def obj(w):
        z=x@w
        return np.logaddexp(0.,-z).mean()+.015*(w@w),-(x.T@expit(-z))/len(x)+.03*w
    opt=minimize(obj,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    assert opt.success
    return opt.x


def measure(d,bank,states,oracle,method):
    device=bank['table'].device;row=(d['pair_pos']>=0)&(d[method]>=0)&(np.linalg.norm(oracle,axis=1)>.9)
    b=np.flatnonzero(row);vid=np.column_stack([d['pair_pos'][b],d[method][b]])
    iv=bank['table'][bank['cand_idx'][torch.as_tensor(vid,device=device)].long()].cpu().numpy().astype('f4')
    vv=unit(iv);q=vv[:,0]-vv[:,1]
    m={k:(q*v[b]).sum(axis=1).astype(float) for k,v in {**states,'oracle':oracle}.items()}
    m['extra']=m['full']-m['history'];m['placebo']=m['permuted']-m['history']
    cutoff=int(np.sort(d['ts'][b])[len(b)//2]);fit=d['ts'][b]<=cutoff;test=~fit
    assert not np.intersect1d(d['uid'][b[fit]],d['uid'][b[test]]).size
    out={'earlier_calibration_buyers':int(fit.sum()),'later_evaluation_buyers':int(test.sum()),'cutoff_timestamp':cutoff}
    models={};pred={};true=m['oracle'];xbase=['old','recent','common','history']
    for k,cols in [('profile',xbase),('profile_plus_slate',xbase+['extra']),('profile_plus_shuffled',xbase+['placebo']),('profile_plus_oracle',xbase+['oracle'])]:
        x=np.column_stack([m[c] for c in cols])
        x=x/x[fit].std(0).clip(.002)
        ww=logit_fit(x[fit]);pred[k]=x[test]@ww
        ridge=np.linalg.solve(x[fit].T@x[fit]+np.eye(x.shape[1])*.02*fit.sum(),x[fit].T@true[fit]);forecast=x[test]@ridge
        margins=pred[k];models[k]={'pair_accuracy':float(((margins>0)+.5*(margins==0)).mean()),
            'choice_logloss':float(np.logaddexp(0.,-margins).mean()),'future_margin_mse':float(np.mean((forecast-true[test])**2)),
            'future_margin_corr':float(np.corrcoef(forecast,true[test])[0,1]),'logit_weights':ww.tolist()}
    comps={}
    for a,c in [('profile_plus_slate','profile'),('profile_plus_slate','profile_plus_shuffled'),('profile_plus_oracle','profile')]:
        x,y=pred[a],pred[c]
        comps[a+'_minus_'+c]={'repaired':int(((x>0)&(y<=0)).sum()),'broken':int(((x<=0)&(y>0)).sum()),
                  'delta_pair_accuracy':models[a]['pair_accuracy']-models[c]['pair_accuracy'],
                  'delta_choice_logloss':models[a]['choice_logloss']-models[c]['choice_logloss'],
                  'delta_future_margin_mse':models[a]['future_margin_mse']-models[c]['future_margin_mse']}
    out.update(models=models,comparisons=comps)
    return out


def main():
    torch.set_num_threads(3);device=torch.device('cuda');torch.set_float32_matmul_precision('high')
    d,bank,u,clk=held_pack(device);common=common_predict(u,clk,np.load(WORK/'common-coef.npy'))
    models={}
    for k in ARMS:
        m=StateForecaster().to(device);m.load_state_dict(torch.load(WORK/f'forecast-{k}.pt',weights_only=True,map_location=device));models[k]=m
    rows=np.arange(len(u));states=full_predictions(d,bank,u,common,models,rows,device,False)
    v=tangent(unit(d['next_user'].astype('f4')),u);v[np.linalg.norm(v,axis=1)<.00001]=0;oracle=unit(v)
    out={k:measure(d,bank,states,oracle,k) for k in ['pair_hard','pair_neg']}
    (HERE/'partial-results.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v['comparisons'] for k,v in out.items()},flush=True)


if __name__=='__main__':main()
