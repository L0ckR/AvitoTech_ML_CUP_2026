"""Forward chronological segment selection and verification on the old OOF, before either official wave."""
import json
import numpy as np
import polars as pl
from .replay import HERE,groups,gains,fit,public_weight
from ..data import SHARED,WORK
from ...organic_choices.evaluate import baselines,CHOICE
from ...choice_expert.evaluate import FIT_END,TUNE_END,BINS

LIMITS=[(1,50),(51,119),(120,10000)]

def apply(anchor,extra,weights,st,ns):
    off=extra-np.repeat(np.add.reduceat(extra.astype(float),st)/ns,ns)
    return (weights['base']*anchor.astype(float)+weights['expert_standardized']*off/weights['scale']).astype('f4')

def main():
    r,fitmask,anchor,scores,_=baselines();f,i,y,t=[r[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']];st,sz=groups(f)
    prior=pl.read_parquet(CHOICE/'validation-predictions-equal-42-666.parquet')
    assert prior.select('feed_id','item_id','target').cast(r.select('feed_id','item_id','target').schema).equals(r.select('feed_id','item_id','target'))
    personal=prior['direct'].to_numpy().astype(float)-prior['intrinsic'].to_numpy().astype(float)
    sr=pl.read_parquet(SHARED/'query.parquet',columns=['wave']);flag=np.memmap(WORK/'scores.bin',mode='r',dtype='f4',shape=(len(sr),2,7))[(sr['wave']=='v').to_numpy(),0,1]>0
    times=t[st][fitmask[st]];half=int(np.median(times));one=fitmask&(t<=half);two=fitmask&(t>half)
    bweight=fit(anchor,personal,y,f,one); strict=apply(anchor,personal,bweight,st,sz)
    bins=json.loads(BINS.read_text())['bins'];output={'split_timestamp':half,'strict_base_weight':bweight,'variants':{}}
    for k,b in [('strict_first_half_base',strict),('archived_choice_release',scores['choice_release'])]:
        a=fit(b,flag,y,f,one);second=fit(b,flag,y,f,two);s=apply(b,flag,a,st,sz);rev=apply(b,flag,second,st,sz)
        def eval(m,pred):
            sel=m[st];n=sz[sel];ff,ii,yy=f[m],i[m],y[m];d=gains(pred[m],ff,yy,ii)[1]-gains(b[m],ff,yy,ii)[1]
            return n,d,[{'feed_count':int(q.sum()),'gain':float(d[q].mean())} for q in [(n>=lo)&(n<=hi) for lo,hi in LIMITS]]
        regions={};vectors={}
        for label,m,pred in [('selection_OOF',one,s),('forward_verification_OOF',two,s),('reverse_cross_fit_OOF',one,rev),('early',(t>FIT_END)&(t<=TUNE_END),s),('late',t>TUNE_END,s)]:
            n,d,res=eval(m,pred);regions[label]=res;vectors[label]=(n,d)
        chosen=[i for i,row in enumerate(regions['selection_OOF']) if row['gain']>0]
        passed=[i for i in chosen if regions['forward_verification_OOF'][i]['gain']>0]
        gated={}
        for name,(n,d) in vectors.items():
            ok=np.zeros(len(n),bool)
            for j in passed:
                lo,hi=LIMITS[j];ok|=(n>=lo)&(n<=hi)
            out=np.where(ok,d,0.);gated[name]={'raw':float(out.mean()),'public_mix':float(public_weight(out,n,bins))}
        output['variants'][k]=dict(first_half_bonus=a,second_half_bonus=second,by_length=regions,selected=[LIMITS[q] for q in chosen],passed=[LIMITS[q] for q in passed],applied=gated)
    (HERE/'segment.json').write_text(json.dumps(output,indent=2)+'\n');print(output,flush=True)
if __name__=='__main__':main()
