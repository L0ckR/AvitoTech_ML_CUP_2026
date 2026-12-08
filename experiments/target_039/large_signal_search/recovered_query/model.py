"""Recover a query per slate and fit projections to actual subsequent actions."""
import json
import numpy as np
import polars as pl
from scipy.linalg import cho_factor,cho_solve
from ..market.graph import RAW_VAL,RAW_TRAIN,embeddings
from .prepare import HERE,WORK

ARMS=('common','real','shuffled')
CUT=1789516800
GAP=86400


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-7)


def lookup(matrix,ix):
    ix=np.asarray(ix,dtype=int)
    out=unit(matrix[ix.clip(0)].astype(np.float32)); out[ix<0]=0
    return out


def get_features(row,matrix):
    it, cat, h = np.asarray(row['item_id__embedding_idx']), np.asarray(row['category_id']), np.asarray(row['history__item_id__embedding_idx'],int)
    q = lookup(matrix,it)
    h = h[h>=0]
    _,idx = np.unique(h,return_index=True)
    h=lookup(matrix,h[np.sort(idx)[:96]])
    x = q.copy()
    raw=np.column_stack((row['f1'],row['f2'],row['f2'])).astype(np.float32)
    rng=np.random.default_rng(int(row['feed_id'])+1003151)
    global_mean=x.mean(axis=0)
    fmean=raw.mean(axis=0)
    for c in np.unique(cat):
        i=np.flatnonzero(cat==c)
        raw[i,2]=raw[rng.permutation(i),2]
        x[i]-=(q[i].sum(0)+2*global_mean)/(len(i)+2)
        raw[i]-=(raw[i].sum(0)+2*fmean)/(len(i)+2)
    raw/=np.maximum(.05,np.sqrt(np.mean(raw**2,axis=0)))
    gram=x.T@x
    gram.flat[::len(gram)+1]+=.5
    vec=unit(cho_solve(cho_factor(gram,check_finite=False),x.T@raw,check_finite=False).T)
    # The prior history summary is shared by all arms; it contains no observations after the slate.
    hw=np.exp2(-np.arange(len(h),dtype=np.float32)/12)
    hmean=unit(hw@h) if len(h) else np.zeros(128,np.float32)
    common=np.concatenate((unit(np.asarray(row['user_embedding'],np.float32)),unit(global_mean),hmean,vec[0]))
    return q,h,common,vec[1],vec[2]


def ridge(X,y):
    x=np.column_stack((X,np.ones(len(X),np.float32)))
    gram=x.T@x
    gram.flat[::len(gram)+1]+=5.
    gram[-1,-1]-=4.99
    return cho_solve(cho_factor(gram,check_finite=False),x.T@y,check_finite=False)


def predict(x,w):
    return unit(x@w[:-1]+w[-1])


def arrays(common,own,shuf):
    return [common, np.column_stack((common,own)),np.column_stack((common,shuf))]


def main():
    data=pl.read_parquet(WORK/'production.parquet')
    mat=embeddings(RAW_TRAIN)
    Xa,Xb,Xs=[],[],[]
    for row in data.iter_rows(named=True):
        _,_,a,b,s=get_features(row,mat)
        Xa.append(a); Xb.append(b); Xs.append(s)
    X=arrays(*map(np.stack,(Xa,Xb,Xs)))
    y=lookup(mat,data['future_ix'].to_numpy())
    user=data['user_id'].to_numpy()
    holduser=data.select(pl.col('user_id').hash(seed=9851)).to_series().to_numpy()%4==0
    test=holduser & (data['timestamp'].to_numpy()>CUT+GAP)
    train=~holduser & (data['future_timestamp'].to_numpy()<CUT)
    assert not np.intersect1d(user[train],user[test]).size and train.sum()>500 and test.sum()>100
    # Pair with another buyer's actual action from the same category and period, close in time.
    idx=np.flatnonzero(test)
    order=np.lexsort((user[idx],data['timestamp'].to_numpy()[idx],data['future_cat'].to_numpy()[idx]))
    choices=idx[order]
    pair=[]
    for j,k in enumerate(choices):
        for n in (1,-1,2,-2,3,-3):
            z=j+n
            if z<0 or z>=len(choices):continue
            m=choices[z]
            if (data['future_cat'][int(k)]==data['future_cat'][int(m)] and user[k]!=user[m] and
                data['future_item'][int(k)]!=data['future_item'][int(m)] and
                abs(int(data['timestamp'][int(k)])-int(data['timestamp'][int(m)]))<=86400):
                pair.append((k,m));break
    i,j=np.array(pair).T
    outputs={}
    stat={}
    for name,x in zip(ARMS,X):
        pred=predict(x[i],ridge(x[train],y[train]))
        gap=((y[i]-y[j])*pred).sum(1)
        stat[name]=dict(correct=float((gap>0).mean()+.5*(gap==0).mean()),margin=float(gap.mean()))
        outputs[name]=ridge(x,y)
    np.savez(WORK/'weights.npz',**outputs)
    report=dict(train=int(train.sum()),test=int(test.sum()),matched_events=len(i),unique_test_buyers=len(np.unique(user[i])),
                source_feeds=len(y),early_train_labels_max=int(data['future_timestamp'].to_numpy()[train].max()),
                test_inputs_min=int(data['timestamp'].to_numpy()[i].min()),match='different buyers, same actual next category, within 24 hours',
                actual_next_item_retrieval=stat)
    (HERE/'actions.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)

if __name__=='__main__':
    main()
