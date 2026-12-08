"""Does a reconstructed f2 query select useful historical events in randomized slates?"""
import json
import numpy as np
import polars as pl
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg
from experiments.target_039.learner.fit import TUNE_END,FIT_END
from experiments.target_039.position_permutation.refit.evaluate import official_scorer
from ..market.graph import RAW_VAL,embeddings
from ..market.score import fit_model
from scipy.optimize import minimize
from scipy.special import expit
from ..personal_matrix.evaluate import BASE
from .prepare import HERE,WORK
from .model import ARMS,get_features,predict,unit,lookup


def summarize(q,h,direction):
    if not len(h):
        return np.zeros((len(q),3),np.float32)
    score=h@direction
    recency=np.exp2(-np.arange(len(h),dtype=np.float32)/32)
    weights=np.exp(10*(score-score.max()))*recency
    weights/=weights.sum()
    nearest=np.argsort(-score,kind='stable')[:4]
    return np.column_stack((q@unit(weights@h),(q@h[nearest].T).max(axis=1),q@h[np.argmax(score)]))


def hist_test(X,y,cat,feedcat,buyer,time,length,valid):
    # The recent action is evaluated from its raw vector against an unrelated buyer's same-category action.
    # The reconstructed directions X here contain no user vector or history.
    wave=(time>FIT_END).astype(int)+(time>TUNE_END).astype(int)
    refs=[]
    rng=np.random.default_rng(377103)
    for g in range(3):
        use=np.flatnonzero((wave==g)&valid)
        idx=np.lexsort((rng.normal(size=len(use)),cat[use],feedcat[use],(np.log2(length[use])//1).astype(int)))
        rows=use[idx]; found=[]
        for k,a in enumerate(rows):
            for offset in (1,-1,2,-2,3,-3):
                j=k+offset
                if j<0 or j>=len(rows): continue
                b=rows[j]
                if ((buyer[a]==0 or buyer[a]!=buyer[b]) and cat[a]==cat[b] and feedcat[a]==feedcat[b] and
                    int(np.log2(length[a]))==int(np.log2(length[b])) and not np.array_equal(y[a],y[b])):
                    found.append((a,b));break
        refs.append(np.asarray(found).T)
    result={}
    for name,d in X.items():
        sign=1
        records=[]
        for j,(a,b) in enumerate(refs):
            gap=np.einsum('ij,ij->i',d[a],y[a]-y[b])
            if j==0:
                sign=1 if gap.mean()>=0 else -1
            records.append({'pairs':len(a),'own_selected':float((sign*gap>0).mean()+.5*(gap==0).mean()),'margin':float(sign*gap.mean())})
        result[name]=dict(sign=sign,early=records[1],late=records[2])
    margins={}
    for subset in [('content','user','f1'),('content','user','f1','real'),('content','user','f1','shuffled')]:
        matrices=[]
        for a,b in refs:
            matrices.append(np.column_stack([np.einsum('ij,ij->i',X[k][a],y[a]-y[b]) for k in subset]))
        fit=matrices[0]
        def fun(w):
            z=fit@w
            return np.logaddexp(0,-z).mean()+.0001*(w@w), -fit.T@expit(-z)/len(z)+.0002*w
        sol=minimize(fun,np.zeros(len(subset)),jac=True,method='L-BFGS-B');assert sol.success
        key='common' if len(subset)==3 else subset[-1]
        margins[key]={}
        for label,m in zip(('fit','early','late'),matrices):
            gap=m@sol.x
            margins[key][label]=dict(n=len(gap),accuracy=float((gap>0).mean()+.5*(gap==0).mean()),logloss=float(np.logaddexp(0,-gap).mean()))
    result['incremental_no_history']=margins
    return result


def main():
    with np.load(BASE) as base_file:
        base={k:base_file[k] for k in ("feed","item","y","t","fit","size","ranks")}
    val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('feed_id','timestamp','user_id','item_id','item_id__embedding_idx','category_id','f1','f2','user_embedding',
                    'history__item_id__embedding_idx','history__category_id').sort('feed_id').collect()
    raw=embeddings(RAW_VAL)
    with np.load(WORK/'weights.npz') as weights_file:
        weights={k:weights_file[k] for k in ARMS}
    sets={k:[] for k in ARMS}
    grouped={k:[] for k in ('real','shuffled','content','user','f1','action','category','feed_category','valid','length')}
    cursor=0
    for row in val.iter_rows(named=True):
        cand,h,common,own,shuf=get_features(row,raw)
        order=np.argsort(row['item_id'],kind='stable')
        q=cand[order]
        sl=slice(cursor,cursor+len(q)); cursor+=len(q)
        assert np.all(base['feed'][sl]==row['feed_id']) and np.array_equal(np.asarray(row['item_id'])[order],base['item'][sl])
        ix=np.asarray(row['history__item_id__embedding_idx'],int)
        first=np.flatnonzero(ix>=0)
        for k,v in [('real',own),('shuffled',shuf),('content',common[128:256]),('user',common[:128]),('f1',common[384:512]),('length',len(q)),('feed_category',int(np.bincount(row['category_id']).argmax())),
                    ('action',lookup(raw,ix[first[:1]])[0] if len(first) else np.zeros(128,np.float32)),
                    ('category',int(row['history__category_id'][first[0]]) if len(first) else -1),('valid',bool(len(first)))]:
            grouped[k].append(v)
        for name,vec in zip(ARMS,(None,own,shuf)):
            x=common if vec is None else np.r_[common,vec]
            forecast=predict(x,weights[name])
            out=[q@forecast,summarize(q,h,forecast)]
            if vec is not None: out.extend([summarize(q,h,vec),summarize(q,h,-vec)])
            sets[name].append(np.column_stack(out))
    grouped={k:np.asarray(v) for k,v in grouped.items()}
    fh=hist_test({k:grouped[k] for k in ('content','user','f1','real','shuffled')},grouped['action'],grouped['category'],grouped['feed_category'],
                 val['user_id'].to_numpy(),val['timestamp'].to_numpy(),grouped['length'],grouped['valid'])
    f,it,y,t,u=(base[k] for k in ('feed','item','y','t','fit'))
    rank=base['ranks']
    frac=(rank-.5)/base['size'];scale=np.log(frac/(1-frac))
    preds={'incumbent':rank}
    for k,ls in sets.items():
        features=np.ascontiguousarray(np.vstack(ls))
        preds['standalone_'+k]=ordinal(f,it,features[:,0])
        preds[k]=ordinal(f,it,fit_model(scale,y,f,features,u))
    out={'history_check':fh,'fit_feeds':int(len(np.unique(f[u]))),'metrics':{}}
    judge=official_scorer()
    for name,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        part=pl.DataFrame({'feed_id':f[mask],'target':y[mask]})
        nd={}
        for key,vv in preds.items():
            s=vv[mask]
            _,nd[key]=per_feed_ndcg(f[mask],y[mask],s)
            m=judge(part.with_columns(pl.Series('score',s)))
            np.testing.assert_allclose(m['ndcg'],nd[key].mean(),atol=1e-12,rtol=0)
        per=nd['real']-nd['incumbent']
        out['metrics'][name]={'n':len(per),'values':{k:float(v.mean()) for k,v in nd.items()},'vs_incumbent':float(per.mean()),
                       'vs_shuffled':float((nd['real']-nd['shuffled']).mean()),
                       'vs_common':float((nd['real']-nd['common']).mean()),
                       'improved':int((per>1e-12).sum()),'worsened':int((per< -1e-12).sum()),
                       'top_changes':int(((preds['real'][mask]==base['size'][mask]) & (rank[mask]!=base['size'][mask])).sum())}
    print(out,flush=True)
    (HERE/'ranking.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
