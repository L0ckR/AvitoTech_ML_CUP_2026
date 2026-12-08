"""Exchange concrete rival listing IDs between two exposures and re-score their vectors for the receiving buyer."""
import json
import numpy as np
import polars as pl
from .dataset import HERE,WORK,STAGE,RAW_TRAIN,embeddings,hashed
from .witness import matrices,edge_stat,fit


def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-8)


def read():
    dest=WORK/'exact-rivals.npz'
    if dest.exists():return dict(np.load(dest))
    d=pl.read_parquet(WORK/'pair-sources.parquet',columns=['feed_id','item_id']).with_row_index('row');wanted=d['feed_id'].unique();table=embeddings(RAW_TRAIN)
    n=len(d);u=np.zeros((n,128),'i1');hist=np.full((n,6),-1,'i4');cand=np.full(n,-1,'i4');nearest=np.full((n,8),-1,'i4');peerid=np.full((n,8),-1,'i4');sim=np.full((n,8),-1,'f4');fcount=np.zeros(n,'i1')
    indexed=d.group_by('feed_id').agg('item_id','row')
    for path in sorted(json.loads((STAGE/'inventory.json').read_text()).values()):
        raw=(pl.scan_parquet(path).select('feed_id','item_id','category_id','item_id__embedding_idx','user_embedding','history__item_id__embedding_idx').filter(pl.col('feed_id').is_in(wanted.implode())).collect().join(indexed,on='feed_id',suffix='_requested',validate='1:1'))
        for feed,items,cats,ix,uu,hh,requested,rows in raw.iter_rows():
            items=np.asarray(items);cats=np.asarray(cats);ix=np.asarray(ix);positions=np.array([np.flatnonzero(items==i)[0] for i in requested]);v=unit(table[ix.clip(0)].astype('f4'));simil=v[positions]@v.T
            valid=(items[positions,None]!=items[None,:])&(cats[positions,None]==cats[None,:])&(ix[None,:]>=0);simil[~valid]=-2
            chosen=np.argsort(-simil,axis=1,kind='stable')[:,:8];vs=np.take_along_axis(simil,chosen,axis=1);ok=vs>-.5
            for j,row in enumerate(rows):
                sel=chosen[j,ok[j]];k=len(sel);cand[row]=ix[positions[j]];hist[row,:min(6,len(hh))]=hh[:6];u[row]=uu;fcount[row]+=1
                nearest[row,:k]=ix[sel];peerid[row,:k]=items[sel];sim[row,:k]=vs[j,ok[j]]
    assert np.all(fcount==1) and (cand>=0).all();np.savez(dest,u=u,hist=hist,cand=cand,nearest=nearest,peerid=peerid,sim=sim);return dict(np.load(dest))


def competitor(d,owner,source,table):
    result=[]
    for a in range(0,len(owner),512):
        l=owner[a:a+512];r=source[a:a+512];p=d['nearest'][r];v=unit(table[p.clip(0)].astype('f4'));hidx=d['hist'][l];h=unit(table[hidx.clip(0)].astype('f4'));u=unit(d['u'][l].astype('f4'));f=unit(table[d['cand'][l]].astype('f4'));cos=(v*f[:,None]).sum(-1);uc=(v*u[:,None]).sum(-1);uf=(f*u).sum(1)
        hc=(v@h.transpose(0,2,1));hc=np.where(hidx[:,None,:]>=0,hc,-1).max(2);hf=np.where(hidx>=0,(h*f[:,None]).sum(-1),-1).max(1);arr=[]
        for tau in (.60,.75,.875):
            valid=(p>=0)&(cos>=tau);n=valid.sum(1);has=n>0;su=uc-uf[:,None];sh=hc-hf[:,None];combo=su+.65*sh
            arr.extend([np.log1p(n),np.where(has,np.where(valid,cos,-2).max(1),tau)-tau]);
            for score in (su,sh,combo):arr.extend([np.where(has,np.where(valid,score,-5).max(1),0), (valid*score).sum(1)/n.clip(1),((score>0)&valid).sum(1)/n.clip(1)])
        result.append(np.column_stack(arr))
    return np.vstack(result)


def main():
    rows=pl.read_parquet(WORK/'pair-sources.parquet');b,_,_=matrices(rows);pairs=dict(np.load(WORK/'pairs.npz'));d=read();tab=embeddings(RAW_TRAIN);fold=(hashed(rows['item_id'].to_numpy())>>5)%2;summary={}; weights={}
    for scope in ('all','later','other_category_later'):
        blocks={}
        for period in ('fit','held'):
            l,r=pairs[scope+'_'+period].T;ix=np.r_[l,r];rev=np.r_[r,l];actual=competitor(d,ix,ix,tab);donor=competitor(d,ix,rev,tab);
            blocks[period]=(b[ix],actual,donor,np.column_stack((np.arange(len(l)),np.arange(len(l))+len(l))),fold[l]);
        bt,ct,ft,train,tk=blocks['fit'];be,ce,fe,test,ek=blocks['held'];scores={k:np.empty(len(ek)) for k in ('base','real','control','real_with_foreign_ids','effect_only')}
        stored={'real':[],'control':[]}
        for k in (0,1):
            tri=train[tk!=k];use=ek==k;l,r=test[use].T;db=be[l]-be[r];dreal=ce[l]-ce[r];ddonor=fe[l]-fe[r]
            wn=fit(bt,ct,tri,'base',498);wr=fit(bt,ct,tri,'real',498);wd=fit(bt,ft,tri,'real',498)
            stored['real'].append(wr[bt.shape[1]:]);stored['control'].append(wd[bt.shape[1]:]);
            scores['base'][use]=db@wn;scores['real'][use]=db@wr[:bt.shape[1]]+dreal@wr[bt.shape[1]:];scores['control'][use]=db@wd[:bt.shape[1]]+ddonor@wd[bt.shape[1]:];scores['real_with_foreign_ids'][use]=db@wr[:bt.shape[1]]+ddonor@wr[bt.shape[1]:];scores['effect_only'][use]=dreal@wr[bt.shape[1]:]
        for key,w in stored.items():weights[scope+'_'+key]=np.mean(w,axis=0)
        summary[scope]={'fit_pairs':len(train),'held_pairs':len(test),'witness':{a:edge_stat(z) for a,z in scores.items()}};print(scope,summary[scope],flush=True)
    np.savez(WORK/'specific-weights.npz',**weights)
    (HERE/'swapped-ids.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
