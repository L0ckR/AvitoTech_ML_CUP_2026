"""Check continuous intrinsic semantic scores in an unaltered set of unseen comparators."""
import json
import numpy as np
import lightgbm as lgb
import torch
from scipy.stats import rankdata
from .train import Metric,pair_features
from .prepare import HERE,WORK


def main():
    torch.set_num_threads(2)
    z=np.load(WORK/'slate_pairs.npz');x=z['pairs'];a,b=x[:,:128],x[:,128:];y=z['y'];sizes=z['sizes'];cross=z['cross']
    scores={'cosine':(a*b).sum(1)}
    for seed in [42,666]:
        net=Metric();net.load_state_dict(torch.load(WORK/f'metric-{seed}.pt',weights_only=True,map_location='cpu'));net.eval()
        with torch.inference_mode():
            eval_one=lambda u:torch.cat([net.encode(m) for m in torch.split(torch.tensor(u),4096)]).numpy()
            scores[f'siamese_{seed}']=(eval_one(a)*eval_one(b)).sum(1)
    scores['siamese']=(scores['siamese_42']+scores['siamese_666'])*.5
    for kind,full in [('summary',False),('full',True)]:
        model=lgb.Booster(model_file=str(WORK/f'tree_{kind}.txt'))
        scores['tree_'+kind]=model.predict(pair_features(a,b,full),num_threads=3)
    out={};pair_rows={};offset=np.r_[0,np.cumsum(sizes)]
    for model,s in scores.items():
        auc=[];top=[];pos=[]
        for l,r in zip(offset[:-1],offset[1:]):
            yy=y[l:r];ss=s[l:r];n=int(yy.sum());m=len(yy)-n
            auc.append((rankdata(ss)[yy].sum()-n*(n+1)/2)/(m*n))
            top.append(yy[ss==ss.max()].mean());pos.append(n)
        auc,top=np.asarray(auc),np.asarray(top);pair_rows[model]=(auc,top)
        out[model]={}
        for label,mask in [('all',np.ones(len(sizes),bool)),('different_f2',cross),('same_f2',~cross)]:
            out[model][label]={'slates':int(mask.sum()),'pairs':int(sizes[mask].sum()),'positives':int(np.array(pos)[mask].sum()),
                               'positive_above_negative':float(auc[mask].mean()),'positive_first':float(top[mask].mean())}
    ta,tt=pair_rows['siamese'];ua,ut=pair_rows['cosine']; d=ta-ua
    paired=dict(full_slates=len(sizes),top1_fixed=int(((tt>ut)&(ut==0)&(tt==1)).sum()),
                top1_lost=int(((tt<ut)&(ut==1)&(tt==0)).sum()),top1_difference=float(np.mean(tt-ut)),
                pair_auc_higher=int((d>1e-12).sum()),pair_auc_lower=int((d< -1e-12).sum()),
                mean_auc_diff=float(d.mean()))
    (HERE/'paired_slate.json').write_text(json.dumps(paired,indent=2)+'\n')
    (HERE/'whole_slate_relation.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v['all'] for k,v in out.items()})
if __name__=='__main__':main()
