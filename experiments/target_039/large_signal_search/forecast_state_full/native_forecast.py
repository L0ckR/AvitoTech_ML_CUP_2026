"""How much of the native source oracle can the honest forecaster recover on identical slates?"""
import json

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from .model import StateForecaster
from .native_oracle import CACHE, freeze
from .partial import held_pack
from .run import ARMS, HERE, WORK, common_predict, full_predictions, tangent, unit
from ..choice_expert.evaluate import calibration, official_scorer, ranked_metrics


def main():
    device=torch.device('cuda')
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    selected,_=freeze()
    with np.load(WORK/'train.npz') as pack:
        selected=selected[pack['held'][selected]]
    assert len(selected)==3500
    d,bank,u,clk=held_pack(device,selected,ranking=True)
    common=common_predict(u,clk,np.load(WORK/'common-coef.npy'))
    models={}
    for key in ARMS:
        m=StateForecaster().to(device)
        m.load_state_dict(torch.load(WORK/f'forecast-{key}.pt',weights_only=True,map_location=device))
        models[key]=m
    states=full_predictions(d,bank,u,common,models,np.arange(len(selected)),device,False)
    states['full_minus_history']=states['full']-states['history']
    states['permuted_minus_history']=states['permuted']-states['history']
    states['oracle']=unit(tangent(unit(d['next_user'].astype('f4')),u))
    keys=['full','history','permuted','full_minus_history','permuted_minus_history','oracle']
    signal={k:np.empty(len(d['item']),'f4') for k in keys}
    size=d['size']
    owners=np.repeat(np.arange(len(size)),size)
    for a in range(0,len(owners),16384):
        sl=slice(a,a+16384)
        cv=F.normalize(bank['table'][bank['cand_idx'][sl].long()].float(),dim=-1).cpu().numpy()
        for k in keys:
            signal[k][sl]=np.einsum('ij,ij->i',cv,states[k][owners[sl]])
    feeds=np.repeat(d['feed'],size)
    ff=pl.DataFrame({'feed_id':feeds,'item_id':d['item']})
    native=ff.join(pl.read_parquet(CACHE/'scores.parquet'),on=['feed_id','item_id'],how='left',maintain_order='left',validate='1:1')
    assert not native['native'].null_count() and len(native)==len(feeds)
    anchor=native['native'].to_numpy()
    cutoff=int(np.median(d['ts']))
    earlier=d['ts']<=cutoff
    assert not np.intersect1d(d['uid'][earlier],d['uid'][~earlier]).size
    fit=np.repeat(earlier,size)
    test=~fit
    labels=d['target']
    judge=official_scorer()
    scores={'native':anchor}
    weights={}
    for key in keys:
        scores[key],weights[key]=calibration(anchor.astype(float),signal[key],labels,feeds,fit,d['offset'][:-1],size)
    metrics={}
    for key,s in scores.items():
        v,top=ranked_metrics(s[test],feeds[test],d['item'][test],labels[test])
        off=judge(pl.DataFrame({'feed_id':feeds[test],'target':labels[test],'score':s[test]}))['ndcg']
        np.testing.assert_allclose(v.mean(),off,rtol=0,atol=1e-12)
        metrics[key]=(v,labels[test][top])
    def compare(k,ref):
        x,px=metrics[k]
        y,py=metrics[ref]
        return {'delta_ndcg':float(np.mean(x-y)),'helped':int((x>y+1e-12).sum()),'harmed':int((x<y-1e-12).sum()),
                'fixed_top1':int(((px>0)&(py==0)).sum()),'spoiled_top1':int(((px==0)&(py>0)).sum())}
    out={'time_cutoff':cutoff,'calibration_feeds':int(earlier.sum()),'held_feeds':int((~earlier).sum()),'held_candidates':int(test.sum()),
         'method':'Source-only auxiliary diagnostic after official scoring. The 3500 stable native-r02 buyers are all disjoint from forecasting. The earlier half calibrates a standardized listwise addition; the later half evaluates on the very same full candidate sets for forecast and oracle.',
         'native_model_exposure':'The frozen r02 may have seen these production slates during its original training.',
         'weights':weights,'ndcg':{k:float(v.mean()) for k,(v,_) in metrics.items()},
         'versus_native':{k:compare(k,'native') for k in keys},'full_minus_history_vs_shuffle_minus_history':compare('full_minus_history','permuted_minus_history')}
    (HERE/'native-forecast.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['calibration_feeds'],out['held_feeds'],out['ndcg'],flush=True)


if __name__=='__main__':
    main()
