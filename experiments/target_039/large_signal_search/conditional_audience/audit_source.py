"""Recreate the archived source-model weights and validate its buyer-choice margin on tighter position strata."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,CUT,RAW_TRAIN,embeddings
from .fit import train,features,unit


def main():
    df=pl.read_parquet(WORK/'pairs.parquet');uids=np.load(WORK/'buyers.npy',mmap_mode='r');table=embeddings(RAW_TRAIN);archive=json.loads((HERE/'results.json').read_text())
    a,b,ox,cat,pt,nt,px,nx=[df[c].to_numpy() for c in ['positive','negative','ix','category_id','positive_t','negative_t','positive_pos','negative_pos']]
    u=unit(uids[a])-unit(uids[b]);v=unit(table[ox]);xx=features(v,cat);early=(pt<CUT)&(nt<CUT);held=~early;delta=np.abs(pt-nt); scores={}
    for arm,sham in [('real',False),('sham',True)]:
        W=train(xx[early],u[early],sham=sham)
        scores[arm]=np.einsum('ij,ij->i',xx[held]@W,u[held])
    scores['cosine']=(u[held]*v[held]).sum(1)
    counts={};wh=held.sum()
    for name,m in [('held',np.ones(wh,bool)),('identical_position',px[held]==nx[held]),('identical_position_and_within_six_hours',(px[held]==nx[held])&(delta[held]<=6*3600))]:
        counts[name]=dict(pairs=int(m.sum()),accuracy={k:float(np.mean((l[m]>0)+.5*(l[m]==0))) for k,l in scores.items()})
    for k,report in [('cosine','cos'),('real','real_content'),('sham','sham_content')]:
        np.testing.assert_allclose(counts['held']['accuracy'][k],archive['source']['all']['accuracy'][report],atol=1e-12,rtol=0)
    for name,m in [('early',early),('late',held)]:
        _,r=np.unique(np.r_[a[m],b[m]],return_counts=True)
        counts[name+'_demonstrations']=dict(individual_interactions=int(m.sum())*2,unique_buyers=len(r),counts_one_buyer_in_multiple_pairs=int((r>1).sum()),max_pairs_per_buyer=int(r.max()))
    (HERE/'audit-source.json').write_text(json.dumps(counts,indent=2)+'\n');print(counts)
if __name__=='__main__':main()
