"""Conditional logistic model for opposite outcomes of the same exact listing plus an exact-ID residual."""
import json
import numpy as np
import polars as pl
from scipy.special import expit
from .data import WORK,HERE,CUT,RAW_TRAIN,embeddings
from ..market.graph import RAW_VAL
from ..exact_covisits.release.features import VAL,TEST
from ..analog_witness.evaluate import flags,frozen
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer,BINS,transfer
from ..exact_covisits.recent.release import apply
from ..exact_covisits.recent.data import HERE as EXACT
from ..cross_category_audience.evaluate import combine
from ..organic_choices.evaluate import baselines

DIM=128
NCAT=54
PROJ=np.random.default_rng(51624).normal(0,1,size=(DIM,64)).astype('f4')
def unit(v):
    x=v.astype('f4')
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-7)
def features(v,c):
    c=np.where((c>=0)&(c<NCAT),c,NCAT).astype('i4')
    r=np.maximum(v@PROJ,0)/8
    enc=np.zeros((len(c),NCAT+1),'f4');enc[np.arange(len(c)),c]=1
    return np.column_stack((v,r,enc))
def train(X,D,seed=17,sham=False):
    rng=np.random.default_rng(seed)
    # Fixed coin per actual matched pair across all passes.
    side=(2*rng.integers(2,size=len(X))-1).astype('f4') if sham else np.ones(len(X),'f4')
    W=np.zeros((X.shape[1],DIM),'f4');avg=W.copy();sq=W.copy()
    step=0
    for epoch in range(10):
        for j in np.array_split(rng.permutation(len(X)),max(1,(len(X)+2047)//2048)):
            x,du=X[j],D[j]
            z=((x@W)*du).sum(1)*side[j]
            grad=x.T@((-side[j]*expit(-z))[:,None]*du)/len(j)+.00018*W
            step+=1;avg=.9*avg+.1*grad;sq=.99*sq+.01*grad**2
            lr=.012/(1+.25*epoch);W-=lr*(avg/(1-.9**step))/(np.sqrt(sq/(1-.99**step))+.00001)
    return W

def bank(ids,D,Wfit,X,side):
    terms,inv,n=np.unique(ids,return_inverse=True,return_counts=True)
    rng=np.random.default_rng(36031)
    signs=np.ones(len(ids),'f4') if side=='real' else (2*rng.integers(2,size=len(ids))-1).astype('f4')
    sums=np.zeros((len(n),DIM),'f4')
    for l in range(0,len(ids),20000):np.add.at(sums,inv[l:l+20000],D[l:l+20000]*signs[l:l+20000,None])
    return (terms,n,sums)

def source_predict(items,v,c,du,W,mem):
    general=np.einsum('ij,ij->i',features(v,c)@W,du,optimize=True)
    term,n,tot=mem;j=np.searchsorted(term,items).clip(max=len(term)-1)
    covered=term[j]==items
    raw=np.einsum('ij,ij->i',tot[j],du,optimize=True)/(n[j]+4)
    return general,raw*covered,covered
def train_period(frame,ro,user,table,mask):
    ix=np.flatnonzero(mask);data=frame[ix]
    D=unit(user[data['positive'].to_numpy()])-unit(user[data['negative'].to_numpy()])
    V=unit(table[data['ix'].to_numpy()]);xx=features(V,data['category_id'].to_numpy())
    ans={}
    for k in ['real','sham']:
        W=train(xx,D,sham=k=='sham');mem=bank(data['item_id'].to_numpy(),D,W,xx,k)
        ans[k]=(W,mem)
    return ans
def held(frame,user,table,mask,models):
    df=frame[np.flatnonzero(mask)]
    dd=unit(user[df['positive'].to_numpy()])-unit(user[df['negative'].to_numpy()])
    v=unit(table[df['ix'].to_numpy()]);ii=df['item_id'].to_numpy();cat=df['category_id'].to_numpy()
    vals={'cos':(dd*v).sum(1)}
    exact=None
    for k,(W,mem) in models.items():
        g,id_value,exact=source_predict(ii,v,cat,dd,W,mem)
        vals[k+'_content']=g;vals[k+'_id']=id_value
    def measure(m):
        return dict(pairs=int(m.sum()),accuracy={k:float(np.mean((sc[m]>0)+.5*(sc[m]==0))) for k,sc in vals.items()})
    return {k:measure(s) for k,s in [('all',np.ones(len(ii),bool)),('seen',exact),('new',~exact)]}
def infer(vdir,models,save):
    candidates=['item_id','item_id__embedding_idx','category_id']
    raw=(pl.read_parquet(str(vdir/'*.parquet'),columns=['feed_id','user_embedding',*candidates]).sort('feed_id').with_row_index('q'))
    rows=raw.select('q','feed_id',*candidates).explode(*candidates).sort('feed_id','item_id',maintain_order=True)
    u=unit(np.asarray(raw['user_embedding'].to_list(),dtype='f4'))
    table=embeddings(RAW_VAL if vdir==VAL else TEST.parent)
    cols={k:[] for k in ['real_content','real_id','sham_content','sham_id','seen']}
    for part in rows.iter_slices(n_rows=20000):
        q,ii,ix,cat=[part[k].to_numpy() for k in ['q',*candidates]]
        v=unit(table[ix.clip(0)]);v[ix<0]=0
        for k,(W,mem) in models.items():
            g,per,exact=source_predict(ii,v,cat,u[q],W,mem)
            cols[k+'_content'].append(g);cols[k+'_id'].append(per.astype('f4'))
        cols['seen'].append(exact)
    ret=rows.select('feed_id','item_id').with_columns(*[pl.Series(k,np.concatenate(lst)) for k,lst in cols.items()]);ret.write_parquet(save)
    return ret

def evaluate(d,reduced,out):
    raw,fit,_,bases,_=baselines()
    assert d.select('feed_id','item_id').cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    f,t,ii,y=[raw[k].to_numpy() for k in ['feed_id','timestamp','item_id','target']]
    judge=official_scorer();bins=json.loads(BINS.read_text())['bins']
    w=json.loads((EXACT/'submission.json').read_text())['calibration'];params={}
    for z,bank in [(d,'recent'),(reduced,'lag')]:
        scores={'base':apply(bases['choice_release'],*flags('val',bank),f,w)}
        out[bank]={}
        for name,inputs in {'primary':['real_content','real_id'],'control':['sham_content','sham_id'],'general':['real_content'],
             'exact':['real_id'],'contrast':['content_difference','id_difference']}.items():
            raw_values=[z[k].to_numpy() if k in z else z['real_'+k.split('_')[0]].to_numpy()-z['sham_'+k.split('_')[0]].to_numpy() for k in inputs]
            if bank=='recent':scores[name],params[name]=combine(scores['base'].astype(float),raw_values,y,fit,f)
            else:scores[name]=frozen(scores['base'],raw_values,f,params[name])
        if bank=='recent':out['weights']=params
        for wave,ok in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
            ff,iii,yy=f[ok],ii[ok],y[ok];a,n=components(ff);nd={};top={}
            for k,sc in scores.items():
                v=sc[ok];nd[k],top[k]=ranked_metrics(v,ff,iii,yy)
                np.testing.assert_allclose(nd[k].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=v)))['ndcg'],atol=1e-12,rtol=0)
            def cmp(k,r):
                delta=nd[k]-nd[r];return dict(delta=float(delta.mean()),ndcg=float(nd[k].mean()),public_length_weighted=transfer(delta,n,bins),
                      top_fixed=int(((yy[top[k]]==1)&(yy[top[r]]==0)).sum()),top_lost=int(((yy[top[k]]==0)&(yy[top[r]]==1)).sum()))
            seen=z['seen'].to_numpy()[ok]
            out[bank][wave]=dict(feeds=len(a),items=len(yy),exact_support=int(seen.sum()),exact_supported_positives=int(yy[seen].sum()),
              base=float(nd['base'].mean()),versus_baseline={k:cmp(k,'base') for k in scores if k!='base'},versus_sham=cmp('primary','control'))
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for bank in ['recent','lag']:print(bank,[(w,m['versus_baseline']['primary']) for w,m in out[bank].items()],flush=True)
def main():
    df=pl.read_parquet(WORK/'pairs.parquet');ro=pl.read_parquet(WORK/'roster.parquet');u=np.load(WORK/'buyers.npy',mmap_mode='r')
    ix=df['positive'].to_numpy();jx=df['negative'].to_numpy()
    assert np.all(ix!=jx) and np.all(ro['user_id'].to_numpy()[ix]!=ro['user_id'].to_numpy()[jx])
    old=df['split'].to_numpy()=='early';table=embeddings(RAW_TRAIN)
    assert not np.intersect1d(np.unique(np.r_[ix[old],jx[old]]),np.unique(np.r_[ix[~old],jx[~old]])).size
    m=train_period(df,ro,u,table,old)
    results={'source':held(df,u,table,~old,m)}
    print(results,flush=True)
    # Age stress uses the same shortened bank as recent/lag.py, cutting four days from the end.
    max_time=ro['timestamp'].max()-4*86400
    age=(df['positive_t'].to_numpy()<=max_time)&(df['negative_t'].to_numpy()<=max_time)
    reduced=infer(VAL,train_period(df,ro,u,table,age),WORK/'lag-val.parquet')
    all_models=train_period(df,ro,u,table,np.ones(len(df),bool))
    v=infer(VAL,all_models,WORK/'recent-val.parquet')
    results.update(training_pairs=int(old.sum()),late_pairs=int((~old).sum()),stress_pairs=int(age.sum()),stress_end=int(max_time))
    evaluate(v,reduced,results)
if __name__=='__main__':main()
