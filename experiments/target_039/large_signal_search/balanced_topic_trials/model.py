"""Transfer the revealed pair preference from two equally represented topics to full randomized slates."""
import json
import numpy as np
import polars as pl
import lightgbm as lgb
from .data import WORK,HERE
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer,BINS,transfer
from ..conditional_audience.data import CUT
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.release import depths
from ..cross_category_audience.evaluate import combine
from ..analog_witness.evaluate import frozen

ARMS=['stock','real','sham','no_sequence']
def read(split):
    root=WORK/split;tr=pl.read_parquet(root/'pairs.parquet')
    g=np.memmap(root/'duels.bin',dtype='f4',mode='r',shape=(len(tr),2,98))
    return tr,g
def design(z,tag):
    s=z[:,:,:18]
    if tag=='stock':center=s
    else:
        p=z[:,:,58:98] if tag=='sham' else z[:,:,18:58]
        if tag=='no_sequence':p=p[:,:,:28]
        center=np.concatenate((s,p),axis=2)
    other=center[:,::-1]
    # Categorical labels retain their own columns; subtract only actual numerical features.
    diff=center-other
    keep=np.r_[np.arange(0,15),np.arange(17,center.shape[2])]
    return np.concatenate((center,other,diff[:,:,keep]),axis=2).reshape(2*len(z),-1)
def train(tr,features,m,tag):
    rows=np.flatnonzero(m);f=tr['feed_id'].to_numpy()[rows];_,idx,n=np.unique(f,return_inverse=True,return_counts=True)
    x=design(features[rows],tag);target=tr['winner'].to_numpy()[rows].astype('i4')
    y=np.column_stack((target,1-target)).ravel()
    weights=np.repeat(1/n[idx],2);offset=18 if tag=='stock' else 46 if tag=='no_sequence' else 58
    p=dict(objective='binary',num_threads=4,learning_rate=.055,num_leaves=23,max_bin=63,lambda_l2=14,
           min_data_in_leaf=130,seed=16221,verbosity=-1,force_col_wise=True)
    return lgb.train(p,lgb.Dataset(x,label=y,weight=weights/weights.mean(),categorical_feature=[15,16,offset+15,offset+16]),num_boost_round=140)
def predict(model,features,tag,rows):
    out=[]
    for a in range(0,len(rows),22000):
        r=rows[a:a+22000];v=model.predict(design(features[r],tag),raw_score=True,num_threads=4).reshape(-1,2)
        out.append((v[:,0]-v[:,1])*.5)
    return np.concatenate(out).astype('f4')
def source_test(t,logits):
    ff=t['feed_id'].to_numpy();win=t['winner'].to_numpy().astype(float)
    a=t['outer'].to_numpy();b=t['inner'].to_numpy()
    key=np.minimum(a,b)*4096+np.maximum(a,b)
    _,ix=np.unique(key,return_inverse=True);a_small=a<b
    flipped=(np.bincount(ix,weights=a_small)[ix]>0)&(np.bincount(ix,weights=~a_small)[ix]>0)
    def subset(mask):
        w=np.unique(ff[mask],return_inverse=True,return_counts=True);wt=1/w[2][w[1]];y=win[mask]
        def stat(v):
            s=v[mask];d=s*(2*y-1)
            return dict(correct=float(np.average((d>0)+.5*(d==0),weights=wt)),log_loss=float(np.average(np.logaddexp(0.,-d),weights=wt)))
        return dict(pairs=int(mask.sum()),buyers=len(w[0]),model={k:stat(v) for k,v in logits.items()})
    return {k:subset(m) for k,m in [('all',np.ones(len(t),bool)),('seen_in_both_layouts',flipped),('same_category',a//64==b//64),
           ('A_won',win==1),('B_won',win==0)]}
def expand(split,data,values,keys):
    frame=pl.read_parquet(WORK/split/'rows.parquet')
    assert frame.select('feed_id','item_id').cast(keys.schema).equals(keys)
    score=data.select('q',pl.col('outer').alias('node')).with_columns(*[pl.Series(k,v) for k,v in values.items()])
    assert score.select(pl.struct('q','node').n_unique()).item()==len(score)
    z=(frame.join(score,on=['q','node'],how='left',validate='m:1',maintain_order='left').with_columns(*[pl.col(k).fill_null(0.) for k in values]))
    return z
def evaluate(t,values,src,name="results.json"):
    raw,fit,_,_,_=baselines();keys=raw.select('feed_id','item_id')
    ff,ts,ii,y=[raw[k].to_numpy() for k in ['feed_id','timestamp','item_id','target']]
    z=expand('val',t,values,keys);base=z['base'].to_numpy();v={k:z[k].to_numpy() for k in values}
    feat={'primary':v['real']-v['stock'],'sham_increment':v['sham']-v['stock'],'direct':v['real'],'stock':v['stock'],
          'no_sequence_increment':v['no_sequence']-v['stock'],'sequence_only':v['real']-v['no_sequence']}
    st,n=components(ff);out={'base':base};weights={};bin_weights=json.loads(BINS.read_text())['bins'];judge=official_scorer()
    cut=int(np.median(ts[st][fit[st]]));half={}
    for k,extra in feat.items():out[k],weights[k]=combine(base.astype(float),[extra],y,fit,ff)
    for h,mask in [('first',fit&(ts<=cut)),('second',fit&(ts>cut))]:
        out[h],half[h]=combine(base.astype(float),[feat['primary']],y,mask,ff)
    waves={}
    for w,mask in [('early',(ts>FIT_END)&(ts<=TUNE_END)),('late',ts>TUNE_END)]:
        f,i,target=ff[mask],ii[mask],y[mask];a,n=components(f);nd={};top={};ranks={}
        for k,sc in out.items():
            s=sc[mask];nd[k],top[k]=ranked_metrics(s,f,i,target);ranks[k]=depths(s,f,i,target)
            np.testing.assert_allclose(nd[k].mean(),judge(pl.DataFrame(dict(feed_id=f,target=target,score=s)))['ndcg'],atol=1e-12,rtol=0)
        def cmp(k,r):
            dz=nd[k]-nd[r];g=ranks[k];prev=ranks[r]
            return dict(ndcg=float(nd[k].mean()),delta=float(dz.mean()),public_mix=transfer(dz,n,bin_weights),
                first_fixed=int(((target[top[k]]>0)&(target[top[r]]==0)).sum()),first_lost=int(((target[top[k]]==0)&(target[top[r]]>0)).sum()),
                deep_to_top10=int(((target>0)&(prev>30)&(g<=10)).sum()),top10_to_deep=int(((target>0)&(prev<=10)&(g>30)).sum()))
        waves[w]=dict(feeds=len(a),base=float(nd['base'].mean()),vs_base={k:cmp(k,'base') for k in out if k!='base'},vs_control=cmp('primary','sham_increment'))
    report=dict(ordinary=src,weights=weights,half_weights=half,waves=waves)
    (HERE/name).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print([(w,d['vs_base']['primary'],d['vs_control']['delta']) for w,d in waves.items()],flush=True)
def main():
    tr,z=read('source');val,zv=read('val');early=tr['timestamp'].to_numpy()<CUT
    assert not np.intersect1d(tr['user_id'].to_numpy()[early],tr['user_id'].to_numpy()[~early]).size
    hold=np.flatnonzero(~early);scores={};vs={}
    for k in ARMS:
        m=train(tr,z,early,k);scores[k]=predict(m,z,k,hold)
        m=train(tr,z,np.ones(len(tr),bool),k);m.save_model(str(WORK/(k+'.txt')))
        vs[k]=predict(m,zv,k,np.arange(len(val)));print('fitted',k,flush=True)
    np.savez(WORK/'val-pred.npz',**vs);np.savez(WORK/'source-pred.npz',**scores)
    data=source_test(tr[hold],scores);data['training_feeds']=int(tr.filter(pl.Series(early))['feed_id'].n_unique());data['training_trials']=int(early.sum())
    print(data['all'],flush=True);evaluate(val,vs,data)
if __name__=='__main__':main()
