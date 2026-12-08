import json
import numpy as np
import polars as pl
from scipy.special import expit
from ..fit import WORK,unit,features,embeddings,RAW_TRAIN,RAW_VAL,VAL,TEST,baselines,flags,apply,EXACT,combine,frozen,components,ranked_metrics,official_scorer,BINS,FIT_END,TUNE_END,transfer
from .data import ROOT,HERE

def numeric(v):
    raw=np.nan_to_num(v,nan=.5).clip(0,1)
    return np.concatenate((raw,raw**2,np.maximum(raw-.5,0)),axis=-1)
def prep():
    p=pl.read_parquet(WORK/'pairs.parquet');offs=np.load(ROOT/'offers.npy');fields=np.load(ROOT/'fields.npy')
    ok=np.flatnonzero((offs[:,:,0]>0).all(1));df=p[ok];o=offs[ok];fc=numeric(fields[ok])
    bank=embeddings(RAW_TRAIN);buyers=np.load(WORK/'buyers.npy',mmap_mode='r')
    uc,un=[unit(buyers[df[k].to_numpy()]) for k in ['positive','negative']]
    va,vc,vb=[unit(bank[ix]) for ix in [df['ix'].to_numpy(),o[:,0,1],o[:,1,1]]]
    cat=df['category_id'].to_numpy()
    fa,fc_item,fb=[features(v,c) for v,c in [(va,cat),(vc,o[:,0,2]),(vb,o[:,1,2])]]
    cosine1=(uc*(va-vc)).sum(1);cosine2=(un*(vb-va)).sum(1)
    return df,dict(A=fa,C=fc_item,B=fb,U=uc,V=un,F1=fc[:,0,0]-fc[:,0,1],F2=fc[:,1,1]-fc[:,1,0],cos1=cosine1,cos2=cosine2,
                   cat=cat,items=df['item_id'].to_numpy(),iB=o[:,1,0],iC=o[:,0,0])
def fit(z,m,tag):
    rng=np.random.default_rng(193);indices=np.flatnonzero(m)
    W=np.zeros((z['A'].shape[1],128),'f4');b=np.zeros(z['F1'].shape[1],'f4');moment,sq=W.copy(),W.copy();mb,sb=b.copy(),b.copy()
    flip=(2*rng.integers(2,size=len(m))-1).astype('f4');t=0
    for epoch in range(13):
        for j in np.array_split(rng.permutation(indices),max(1,(len(indices)+1535)//1536)):
            a,c,n,u,v,f1,f2=[z[k][j] for k in ['A','C','B','U','V','F1','F2']]
            d1=a-c;d2=n-a
            eta1=((d1@W)*u).sum(1)+2.5*z['cos1'][j]+f1@b
            eta2=((d2@W)*v).sum(1)+2.5*z['cos2'][j]+f2@b
            e1=-expit(-eta1);e2=-expit(-eta2)
            g=(d1.T@(e1[:,None]*u)+d2.T@(e2[:,None]*v))/(2*len(j))
            gb=(f1.T@e1+f2.T@e2)/(2*len(j))+.001*b
            if tag!='within':
                side=flip[j] if tag=='sham' else 1.
                dv=u-v
                cos=((dv*a[:,:128]).sum(1))
                signed=(((a@W)*dv).sum(1)+2.5*cos)*side
                grad=-side*expit(-signed)
                g+=.5*(a.T@(grad[:,None]*dv))/len(j)
            g+=.00022*W;t+=1
            moment=.9*moment+.1*g;sq=.99*sq+.01*g*g
            mb=.9*mb+.1*gb;sb=.99*sb+.01*gb*gb
            rate=.011/(1+.22*epoch)
            W-=rate*moment/(1-.9**t)/(np.sqrt(sq/(1-.99**t))+.00001)
            b-=rate*mb/(1-.9**t)/(np.sqrt(sb/(1-.99**t))+.00001)
    return W,b
def shuffled_within_category(cat,items):
    rng=np.random.default_rng(78435);ii=np.arange(len(cat));result=ii.copy()
    for c in np.unique(cat):
        j=ii[cat==c];order=rng.permutation(j);result[order]=np.roll(order,1)
    return result
def check(z,models,mask):
    q=np.flatnonzero(mask);i=shuffled_within_category(z['cat'][q],z['items'][q])
    sw=q[i];diff=z['U'][q]-z['V'][q];vals={}
    for tag,(W,b) in models.items():
        a,c,n,u,v,f1,f2=[z[k][q] for k in ['A','C','B','U','V','F1','F2']]
        signed=lambda a: np.mean(((((a@W)*diff).sum(1)+2.5*(a[:,:128]*diff).sum(1))>0).astype(float))
        g=(z['A'][sw]@W)*diff
        s1=(((a-c)@W)*u).sum(1)+2.5*z['cos1'][q]
        s2=(((n-a)@W)*v).sum(1)+2.5*z['cos2'][q]
        vals[tag]=dict(across_buyers=float(signed(a)),across_different_item_same_category=float(signed(z['A'][sw])),
                       choice_by_positive_buyer=float((s1+f1@b>0).mean()),choice_by_negative_buyer=float((s2+f2@b>0).mean()),
                       personal_only_within=float(np.mean(np.r_[s1,s2]>0)))
    return dict(pairs=len(q),different_listing=int((z['items'][q]!=z['items'][sw]).sum()),models=vals)
def infer(models):
    keys=['item_id','item_id__embedding_idx','category_id']
    raw=pl.read_parquet(str(VAL/'*.parquet'),columns=['feed_id','user_embedding',*keys]).sort('feed_id').with_row_index('q')
    rows=raw.select('q','feed_id',*keys).explode(*keys).sort('feed_id','item_id',maintain_order=True)
    users=unit(np.asarray(raw['user_embedding'].to_list(),dtype='f4'));table=embeddings(RAW_VAL)
    scores={k:[] for k in models}
    for d in rows.iter_slices(n_rows=24000):
        vid=d[keys[1]].to_numpy();x=unit(table[vid.clip(0)]);x[vid<0]=0
        item=features(x,d[keys[2]].to_numpy());u=users[d['q'].to_numpy()]
        for tag,(W,b) in models.items():scores[tag].append(((item@W)*u).sum(1))
    return rows.select('feed_id','item_id').with_columns(*[pl.Series(k,np.concatenate(lst)) for k,lst in scores.items()])
def evaluate(scores,result):
    raw,fitm,_,bases,_=baselines()
    f,ii,y,t=[raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']]
    weight=json.loads((EXACT/'submission.json').read_text())['calibration'];judge=official_scorer()
    mix=json.loads(BINS.read_text())['bins'];coef={}
    for bank in ['recent','lag']:
        sr=scores[bank];assert raw.select('feed_id','item_id').equals(sr.select('feed_id','item_id').cast(raw.select('feed_id','item_id').schema))
        base=apply(bases['choice_release'],*flags('val',bank),f,weight)
        s={k:sr[k].to_numpy() for k in ['both','within','sham']}
        variants={'joint':s['both'],'within':s['within'],'sham':s['sham'],'joint_increment':s['both']-s['within'],'sham_increment':s['sham']-s['within']}
        produced={'base':base}
        for k,v in variants.items():
            if bank=='recent':produced[k],coef[k]=combine(base.astype(float),[v],y,fitm,f)
            else:produced[k]=frozen(base,[v],f,coef[k])
        result[bank]={}
        for w,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
            ff,iii,yy=f[m],ii[m],y[m];a,n=components(ff);nd={};top={}
            for k,sc in produced.items():
                nd[k],top[k]=ranked_metrics(sc[m],ff,iii,yy)
                np.testing.assert_allclose(nd[k].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=sc[m])))['ndcg'],atol=1e-12,rtol=0)
            def compare(k,r):
                dz=nd[k]-nd[r];return dict(delta=float(dz.mean()),ndcg=float(nd[k].mean()),public_mix=transfer(dz,n,mix),
                  first_fixed=int(((yy[top[k]]>0)&(yy[top[r]]==0)).sum()),first_lost=int(((yy[top[k]]==0)&(yy[top[r]]>0)).sum()))
            result[bank][w]=dict(base=float(nd['base'].mean()),all={k:compare(k,'base') for k in variants},
                                 joint_vs_within=compare('joint','within'),joint_vs_sham=compare('joint','sham'))
    result['calibration']=coef;(HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print([(b,w,d['all']['joint']) for b in ['recent','lag'] for w,d in result[b].items()],flush=True)
def main():
    df,z=prep();early=df['split'].to_numpy()=='early';end=int(pl.read_parquet(WORK/'roster.parquet',columns=['timestamp'])['timestamp'].max())-4*86400
    lag=(df['positive_t'].to_numpy()<=end)&(df['negative_t'].to_numpy()<=end)
    tags=['both','within','sham']
    models={k:fit(z,early,k) for k in tags}
    out={'source':check(z,models,~early),'source_training':int(early.sum()),'lag_training':int(lag.sum())};print(out,flush=True)
    sc={}
    for k,mask in [('lag',lag),('recent',np.ones(len(df),bool))]:
        models={tag:fit(z,mask,tag) for tag in tags};sc[k]=infer(models)
        sc[k].write_parquet(ROOT/(k+'-val.parquet'))
        for tag,(W,b) in models.items():np.savez(ROOT/(k+'-'+tag+'.npz'),W=W,b=b)
    evaluate(sc,out)
if __name__=='__main__':main()
